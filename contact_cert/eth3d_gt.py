"""ETH3D RGB-D helpers (depth GT for certificate calibration).

Sequences under dataset_negroni/eth_3d/test/<seq> provide rgb/ + depth/ and
calibration.txt. Absolute poses are not always present in the SLAM test dump;
we expose depth+intrinsics loading for experiments that supply poses separately
(e.g. from COLMAP on rgb/).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_ETH3D_ROOT = Path("~/scratch/dataset_negroni/eth_3d/test").expanduser()


def list_eth3d_sequences(root: Path | str = DEFAULT_ETH3D_ROOT) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "rgb").is_dir() and (p / "depth").is_dir())


def load_eth3d_calibration(seq_dir: Path | str) -> dict:
    """Parse ETH3D calibration.txt (key=value)."""
    seq_dir = Path(seq_dir)
    path = seq_dir / "calibration.txt"
    meta: dict = {}
    if not path.is_file():
        return meta
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        meta[k.strip()] = v.strip()
    return meta


def load_eth3d_depth_png(path: Path | str, scale: float = 1.0 / 5000.0) -> np.ndarray:
    """ETH3D depth PNGs are typically 16-bit millimeters (dataset-dependent)."""
    arr = np.array(Image.open(path))
    depth = arr.astype(np.float64) * scale
    depth[arr == 0] = 0.0
    return depth


def paired_rgb_depth(seq_dir: Path | str, max_frames: int = 40) -> list[dict]:
    seq_dir = Path(seq_dir)
    depth_txt = seq_dir / "depth.txt"
    pairs = []
    if depth_txt.is_file():
        for line in depth_txt.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                pairs.append({"stamp": parts[0], "depth": seq_dir / parts[1]})
    else:
        for p in sorted((seq_dir / "depth").glob("*.png"))[:max_frames]:
            pairs.append({"stamp": p.stem, "depth": p})
    return pairs[:max_frames]
