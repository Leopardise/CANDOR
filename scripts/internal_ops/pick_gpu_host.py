#!/usr/bin/env python3
"""Report local GPU free memory (optional helper before a long PatchMatch run)."""
from __future__ import annotations

import shutil
import subprocess
import sys


def main() -> int:
    if not shutil.which("nvidia-smi"):
        print("nvidia-smi not found — install NVIDIA drivers / CUDA toolkit.")
        return 1
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    print("Local GPUs:")
    for line in out.strip().splitlines():
        idx, name, used, total, util = [x.strip() for x in line.split(",")]
        free = float(total) - float(used)
        print(f"  [{idx}] {name}: used {used}/{total} MiB ({util}% util), free ≈ {free:.0f} MiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
