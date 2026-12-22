"""Runtime and memory accounting for every pipeline stage.

``ResourceMonitor`` records wall time, the peak resident memory of the process
tree (this process, COLMAP, external baselines) while it is active, and, when ``nvidia-smi`` is
available, the peak GPU memory in use on the monitored GPU(s) above the level
at entry. GPU numbers are device-wide, so run one job per GPU when measuring.
"""

from __future__ import annotations

import shutil
import subprocess
import threading
import time

import psutil


def tree_rss_mb() -> float:
    """Resident memory of this process and all its descendants, now.

    Sampled rather than read from getrusage, whose maximum covers the whole
    process lifetime and would charge a stage for an earlier, larger one.
    """
    me = psutil.Process()
    total = 0
    for proc in (me, *me.children(recursive=True)):
        try:
            total += proc.memory_info().rss
        except psutil.Error:
            continue  # exited meanwhile
    return total / 1e6


def gpu_memory_used_mb(gpu_index: str = "0") -> list[float] | None:
    """Memory in use per GPU (MiB) from nvidia-smi, or None without an NVIDIA driver."""
    if shutil.which("nvidia-smi") is None:
        return None
    cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if gpu_index not in ("", "-1"):
        cmd += ["-i", gpu_index]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return [float(x) for x in out.split() if x.strip()]


class ResourceMonitor:
    def __init__(self, gpu_index: str = "0", poll_s: float = 0.5):
        self.gpu_index = gpu_index
        self.poll_s = poll_s
        self.result: dict = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._gpu_base: float | None = None
        self._gpu_peak = 0.0
        self._rss_peak = 0.0

    def _poll(self) -> None:
        while not self._stop.wait(self.poll_s):
            self._rss_peak = max(self._rss_peak, tree_rss_mb())
            used = gpu_memory_used_mb(self.gpu_index) if self._gpu_base is not None else None
            if used:
                self._gpu_peak = max(self._gpu_peak, sum(used))

    def __enter__(self) -> ResourceMonitor:
        self._t0 = time.perf_counter()
        base = gpu_memory_used_mb(self.gpu_index)
        if base is not None:
            self._gpu_base = self._gpu_peak = sum(base)
        self._rss_peak = tree_rss_mb()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self.result = {
            "wall_s": time.perf_counter() - self._t0,
            "peak_rss_mb": max(self._rss_peak, tree_rss_mb()),
            "peak_gpu_mem_mb": self._gpu_peak - self._gpu_base if self._gpu_base is not None else None,
        }
