"""Headless CPU renderer used to create RGB inputs from ground-truth meshes.

The renderer ray-casts every pixel (exact visibility, no GPU/EGL needed) and
shades with a view-independent Lambertian model, so multi-view photometric
consistency holds and SIFT / PatchMatch see a consistent scene. Appearance comes
from mesh vertex colours (ScanNet / Replica) or from a procedural 3D texture
(synthetic scenes, which would otherwise be textureless and unmatchable).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import Camera
from .geometry import unit
from .raycast import RayCaster


@dataclass
class ProceduralTexture:
    """View-consistent texture: colour is a function of 3D position and a label."""

    seed: int = 0
    n_waves: int = 24
    min_wavelength: float = 0.004
    max_wavelength: float = 0.12

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        wl = np.exp(rng.uniform(np.log(self.min_wavelength), np.log(self.max_wavelength), self.n_waves))
        self._k = unit(rng.normal(size=(self.n_waves, 3))) * (2 * np.pi / wl)[:, None]
        self._phase = rng.uniform(0, 2 * np.pi, self.n_waves)
        # Equal amplitudes: fine detail is as strong as coarse, so that feature matching has something to match.
        self._amp = np.full(self.n_waves, np.linalg.norm(wl / wl.sum()) / np.sqrt(self.n_waves))
        self._palette_rng_seed = int(rng.integers(1 << 31))

    def palette(self, label: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self._palette_rng_seed + 7919 * int(label))
        return rng.uniform(0.1, 0.9, 3), rng.uniform(0.1, 0.9, 3)

    def __call__(self, points: np.ndarray, labels: np.ndarray) -> np.ndarray:
        wave = np.sin(points @ self._k.T + self._phase) @ self._amp
        v = 0.5 + 0.5 * np.tanh(3.0 * wave)
        out = np.empty((len(points), 3))
        for lab in np.unique(labels):
            m = labels == lab
            c1, c2 = self.palette(lab)
            out[m] = c1 * (1 - v[m, None]) + c2 * v[m, None]
        return out


@dataclass
class Shading:
    light_dir: tuple[float, float, float] = (0.3, -0.4, 0.85)  # direction towards the light
    ambient: float = 0.35
    background: tuple[float, float, float] = (0.55, 0.6, 0.65)


def render_rgb(
    caster: RayCaster,
    cam: Camera,
    texture: ProceduralTexture | None = None,
    face_labels: np.ndarray | None = None,
    shading: Shading | None = None,
    supersample: int = 1,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render an (H, W, 3) uint8 image of the caster's mesh seen by ``cam``."""
    shading = shading or Shading()
    hi = cam.scaled(supersample) if supersample > 1 else cam
    dirs, _, (h, w) = hi.pixel_rays()
    origins = np.repeat(hi.center[None], len(dirs), axis=0)
    res = caster.cast(origins, dirs)
    hit = res["hit"]
    color = np.tile(np.asarray(shading.background, dtype=np.float64), (len(dirs), 1))
    if np.any(hit):
        face = res["face"][hit]
        pts = origins[hit] + dirs[hit] * res["t"][hit, None]
        mesh = caster.mesh
        if texture is not None:
            labels = face_labels[face] if face_labels is not None else np.zeros(len(face), dtype=np.int64)
            albedo = texture(pts, labels)
        elif mesh.vertex_colors is not None:
            u, v = res["uv"][hit, 0:1], res["uv"][hit, 1:2]
            tri_c = mesh.vertex_colors[mesh.faces[face]]
            albedo = (1 - u - v) * tri_c[:, 0] + u * tri_c[:, 1] + v * tri_c[:, 2]
        else:
            albedo = np.full((len(face), 3), 0.7)
        n = res["normal"][hit]
        n = np.where(((n * dirs[hit]).sum(axis=1) > 0)[:, None], -n, n)  # two-sided: face the camera
        lam = np.clip(n @ unit(np.asarray(shading.light_dir)), 0.0, 1.0)
        color[hit] = albedo * (shading.ambient + (1 - shading.ambient) * lam)[:, None]
    img = color.reshape(h, w, 3)
    if supersample > 1:
        img = img[: cam.height * supersample, : cam.width * supersample]
        img = img.reshape(cam.height, supersample, cam.width, supersample, 3).mean(axis=(1, 3))
    img = img * 255.0
    if noise_std > 0:
        img = img + (rng or np.random.default_rng()).normal(0.0, noise_std, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)
