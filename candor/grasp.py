"""Parallel-jaw grasp planning on a reconstructed mesh, gated by the certificate.

Planning (on any mesh, policy-free):
  1. sample surface points p1 and cast a ray into the material (inside the
     friction cone around -n1) to find the opposite surface p2;
  2. keep antipodal pairs: both outward normals lie inside the friction cone
     of the contact line and the width fits the gripper;
  3. pick a collision-free approach direction for the full gripper (fingers,
     palm, and the approach sweep) against the *whole* mesh, so uncertified
     geometry still counts as an obstacle;
  4. score each grasp with a contact-patch confidence: the face score that
     95% of the area under a finger pad reaches, for the worse of the two pads.

A grasp is *confident* when its patch confidence is >= the certificate
threshold, i.e. at least 95% of each finger pad lands on certified surface. CANDOR's
grasp policy is: rank confident grasps by antipodal quality; abstain if none.

The same jaw-closing simulation is used to verify grasps on the ground-truth
mesh in :mod:`candor.evaluation.grasp`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from .config import GraspConfig, GripperConfig
from .geometry import TriMesh, unit
from .raycast import RayCaster


@dataclass
class Grasps:
    """Struct-of-arrays grasp set. Frame: x = closing axis (finger 1 -> 2), z = approach."""

    center: np.ndarray  # (G, 3)
    axis: np.ndarray  # (G, 3)
    approach: np.ndarray  # (G, 3)
    open_width: np.ndarray  # (G,) finger separation before closing
    contacts: np.ndarray  # (G, 2, 3) planned contact points
    contact_faces: np.ndarray  # (G, 2) face ids on the planning mesh
    quality: np.ndarray  # (G,) antipodal cosine margin in [cos(atan mu), 1]

    def __len__(self) -> int:
        return len(self.center)

    def subset(self, idx: np.ndarray) -> Grasps:
        return Grasps(**{k: v[idx] for k, v in self.__dict__.items()})

    @staticmethod
    def empty() -> Grasps:
        return Grasps(
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            np.zeros((0, 3)),
            np.zeros(0),
            np.zeros((0, 2, 3)),
            np.zeros((0, 2), dtype=np.int64),
            np.zeros(0),
        )

    def to_npz_dict(self) -> dict[str, np.ndarray]:
        return dict(self.__dict__)

    @staticmethod
    def from_npz(data) -> Grasps:
        return Grasps(**{k: np.asarray(data[k]) for k in Grasps.empty().__dict__})


# --------------------------------------------------------------------------- gripper geometry


def _frames(axis: np.ndarray, approach: np.ndarray) -> np.ndarray:
    """(G, 3, 3) rotation whose columns are x = axis, y = z cross x, z = approach."""
    y = np.cross(approach, axis)
    return np.stack([axis, unit(y), approach], axis=2)


def gripper_boxes(open_width: np.ndarray, g: GripperConfig) -> tuple[np.ndarray, np.ndarray]:
    """Box centres and half-extents in the grasp frame: (G, 3 boxes, 3) each.

    Boxes are the two fingers and the palm, each extended backwards along -z
    by the approach distance, so a collision-free result also certifies the
    straight-line approach from the pre-grasp pose.
    """
    w = open_width[:, None]
    tip = g.pad_radius
    f_bot = tip - g.finger_length - g.approach_distance
    p_top = tip - g.finger_length
    p_bot = p_top - g.palm_depth - g.approach_distance
    zeros = np.zeros_like(w)
    f_cz = np.full_like(w, (tip + f_bot) / 2)
    p_cz = np.full_like(w, (p_top + p_bot) / 2)
    centers = np.stack(
        [
            np.concatenate([-(w / 2 + g.finger_thickness / 2), zeros, f_cz], axis=1),
            np.concatenate([+(w / 2 + g.finger_thickness / 2), zeros, f_cz], axis=1),
            np.concatenate([zeros, zeros, p_cz], axis=1),
        ],
        axis=1,
    )
    fh = np.array([g.finger_thickness / 2, g.finger_width / 2, (tip - f_bot) / 2])
    half = np.stack(
        [
            np.broadcast_to(fh, (len(w), 3)),
            np.broadcast_to(fh, (len(w), 3)),
            np.concatenate(
                [w / 2 + g.finger_thickness, np.full_like(w, g.finger_width / 2), np.full_like(w, (p_top - p_bot) / 2)],
                axis=1,
            ),
        ],
        axis=1,
    )
    return centers, half


def _box_shell(half: np.ndarray, spacing: float) -> np.ndarray:
    """Grid points on the six faces of an axis-aligned box centred at the origin."""
    axes = [np.linspace(-h, h, max(int(np.ceil(2 * h / spacing)) + 1, 2)) for h in half]
    pts = []
    for d in range(3):
        a, b = [axes[i] for i in range(3) if i != d]
        A, B = np.meshgrid(a, b, indexing="ij")
        for sign in (-1, 1):
            P = np.empty((A.size, 3))
            P[:, d] = sign * half[d]
            P[:, [i for i in range(3) if i != d]] = np.stack([A.ravel(), B.ravel()], axis=1)
            pts.append(P)
    return np.concatenate(pts)


def gripper_collides(
    caster: RayCaster,
    center: np.ndarray,
    axis: np.ndarray,
    approach: np.ndarray,
    open_width: np.ndarray,
    g: GripperConfig,
) -> np.ndarray:
    """True where the gripper (incl. approach sweep) intersects the mesh surface."""
    n = len(center)
    if n == 0:
        return np.zeros(0, dtype=bool)
    R = _frames(axis, approach)
    box_c, box_h = gripper_boxes(open_width, g)
    hit = np.zeros(n, dtype=bool)
    # 1) a surface strictly inside a box: closest surface point to the box centre lies in the box
    world_c = center[:, None, :] + np.einsum("gij,gbj->gbi", R, box_c)
    cp, _, _ = caster.closest(world_c.reshape(-1, 3))
    local = np.einsum("gji,gbj->gbi", R, cp.reshape(n, 3, 3) - world_c)
    hit |= np.any(np.all(np.abs(local) <= box_h, axis=2), axis=1)
    # 2) a surface crossing a box boundary passes close to a shell grid point
    thr = g.collision_grid * np.sqrt(2) / 2
    for b in range(3):
        for i in np.where(~hit)[0]:
            shell = _box_shell(box_h[i, b], g.collision_grid) + box_c[i, b]
            pts = center[i] + shell @ R[i].T
            if np.any(caster.distance(pts) < thr):
                hit[i] = True
    return hit


# --------------------------------------------------------------------------- jaw closing


def close_jaws(caster: RayCaster, grasps: Grasps, g: GripperConfig, n_ring: int = 8) -> dict[str, np.ndarray]:
    """Close both fingers along the axis until they touch the surface.

    Each finger pad is represented by rays (centre + a ring at 0.7 * pad
    radius). The finger stops at the first hit; every pad ray that touches
    within ``0.15 * pad_radius`` of that first hit belongs to the contact
    patch, whose centroid and mean normal define the contact. Returns contact
    points, unoriented normals, travel per finger and whether each finger
    touched anything before the jaws met.
    """
    G = len(grasps)
    R = _frames(grasps.axis, grasps.approach)
    ang = np.linspace(0, 2 * np.pi, n_ring, endpoint=False)
    offs = np.concatenate([[[0.0, 0.0]], 0.7 * g.pad_radius * np.stack([np.cos(ang), np.sin(ang)], 1)])
    P = len(offs)
    lateral = offs[:, 0:1, None] * R[None, :, :, 1] + offs[:, 1:2, None] * R[None, :, :, 2]  # (P, G, 3)
    patch_tol = 0.15 * g.pad_radius
    out = {}
    for f, sign in ((0, -1.0), (1, 1.0)):
        start = grasps.center + sign * grasps.axis * (grasps.open_width / 2)[:, None]
        origins = start[None] + lateral
        direction = -sign * grasps.axis
        res = caster.cast(
            origins.reshape(-1, 3),
            np.broadcast_to(direction, (P, G, 3)).reshape(-1, 3),
            t_max=np.repeat(grasps.open_width[None], P, 0).reshape(-1),
        )
        t = res["t"].reshape(P, G)
        t_first = t.min(axis=0)
        touched = np.isfinite(t_first)
        in_patch = np.isfinite(t) & (t <= t_first[None] + patch_tol)  # (P, G)
        hits = origins + direction[None] * np.where(np.isfinite(t), t, 0.0)[:, :, None]
        w = in_patch[:, :, None].astype(np.float64)
        pts = (hits * w).sum(0) / np.maximum(w.sum(0), 1.0)
        nrm = res["normal"].reshape(P, G, 3)
        ref = nrm[np.argmin(t, axis=0), np.arange(G)]
        aligned = np.where(((nrm * ref[None]).sum(2) < 0)[:, :, None], -nrm, nrm)
        nrm_mean = unit((aligned * w).sum(0))
        out[f"point{f}"], out[f"normal{f}"], out[f"travel{f}"], out[f"touched{f}"] = pts, nrm_mean, t_first, touched
    return out


def force_closure(p0: np.ndarray, p1: np.ndarray, n0: np.ndarray, n1: np.ndarray, friction: float) -> np.ndarray:
    """Two soft-finger contacts are in force closure iff the contact line lies in both friction cones."""
    line = unit(p1 - p0)
    cos_a = np.cos(np.arctan(friction))
    return (np.abs((n0 * line).sum(1)) >= cos_a) & (np.abs((n1 * line).sum(1)) >= cos_a)


# --------------------------------------------------------------------------- planning


def _cone_directions(base: np.ndarray, half_angle: float, rng: np.random.Generator) -> np.ndarray:
    """Random unit directions within a cone around each base direction."""
    ref = np.where(np.abs(base[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = unit(np.cross(base, ref))
    e2 = np.cross(base, e1)
    cos_t = 1 - rng.random(len(base)) * (1 - np.cos(half_angle))
    sin_t = np.sqrt(1 - cos_t**2)
    phi = rng.uniform(0, 2 * np.pi, len(base))
    return unit(cos_t[:, None] * base + sin_t[:, None] * (np.cos(phi)[:, None] * e1 + np.sin(phi)[:, None] * e2))


def orient_outward(mesh: TriMesh, camera_centers: np.ndarray, n_probe: int = 5000) -> TriMesh:
    """Globally flip a mesh whose *visible* faces mostly point away from the cameras.

    Grasp sampling assumes outward normals. Methods differ in winding
    convention, so each mesh is oriented once using only the input cameras:
    a face that a camera sees unoccluded must face that camera.
    """
    if mesh.is_empty or len(camera_centers) == 0:
        return mesh
    rng = np.random.default_rng(0)
    areas = mesh.face_areas()
    n_probe = min(n_probe, np.count_nonzero(areas))  # zero-area faces cannot be drawn
    if n_probe == 0:
        return mesh
    fi = rng.choice(mesh.n_faces, n_probe, replace=False, p=areas / areas.sum())
    c, n = mesh.face_centers()[fi], mesh.face_normals()[fi]
    _, cam_idx = cKDTree(camera_centers).query(c)
    origin = camera_centers[cam_idx]
    res = RayCaster(mesh).cast(origin, unit(c - origin))
    visible = res["face"] == fi
    if not visible.any():
        return mesh
    facing = ((origin - c) * n).sum(1)[visible]
    if np.mean(facing < 0) > 0.5:
        return TriMesh(mesh.vertices, mesh.faces[:, ::-1].copy(), mesh.vertex_colors)
    return mesh


def plan_grasps(mesh: TriMesh, cfg: GraspConfig, up: np.ndarray | None = None) -> Grasps:
    """Sample collision-free antipodal grasps on an outward-oriented mesh."""
    g = cfg.gripper
    if mesh.is_empty:
        return Grasps.empty()
    rng = np.random.default_rng(cfg.seed)
    caster = RayCaster(mesh)
    normals = mesh.face_normals()
    alpha = np.arctan(g.friction)
    cos_a = np.cos(alpha)

    p1, f1 = mesh.sample(cfg.n_seeds, rng)
    n1 = normals[f1]
    dirs = _cone_directions(-n1, 0.5 * alpha, rng)
    eps = 1e-4 * g.max_width
    res = caster.cast(p1 + eps * dirs, dirs, t_max=g.max_width)
    ok = res["hit"]
    p2 = p1 + dirs * (np.where(ok, res["t"], 0.0) + eps)[:, None]
    f2 = res["face"]
    line = unit(p2 - p1)
    width = np.linalg.norm(p2 - p1, axis=1)
    n2 = np.where(ok[:, None], normals[np.maximum(f2, 0)], 0.0)
    ok &= ((n1 * line).sum(1) <= -cos_a) & ((n2 * line).sum(1) >= cos_a)  # outward normals oppose the squeeze
    ok &= (width >= g.min_width) & (width + 2 * g.clearance <= g.max_width)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return Grasps.empty()
    quality = np.minimum(-(n1[idx] * line[idx]).sum(1), (n2[idx] * line[idx]).sum(1))
    order = idx[np.argsort(-quality, kind="stable")][: cfg.max_candidates]

    center = 0.5 * (p1[order] + p2[order])
    axis = line[order]
    open_w = width[order] + 2 * g.clearance
    # approach candidates perpendicular to the axis, top-down first when gravity is known
    ref = np.where(np.abs(axis[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    e1 = unit(np.cross(axis, ref))
    e2 = np.cross(axis, e1)
    thetas = np.linspace(0, 2 * np.pi, cfg.n_approaches, endpoint=False)
    cand = np.stack([np.cos(t) * e1 + np.sin(t) * e2 for t in thetas], axis=1)  # (G, A, 3)
    if up is not None:
        pref = np.argsort(-(cand @ -unit(np.asarray(up, dtype=np.float64))), axis=1)
        cand = np.take_along_axis(cand, pref[:, :, None], axis=1)
    chosen = np.full(len(order), -1)
    for a in range(cfg.n_approaches):
        todo = np.where(chosen < 0)[0]
        if len(todo) == 0:
            break
        coll = gripper_collides(caster, center[todo], axis[todo], cand[todo, a], open_w[todo], g)
        chosen[todo[~coll]] = a
    keep = chosen >= 0
    sel = order[keep]
    return Grasps(
        center=center[keep],
        axis=axis[keep],
        approach=cand[np.where(keep)[0], chosen[keep]],
        open_width=open_w[keep],
        contacts=np.stack([p1[sel], p2[sel]], axis=1),
        contact_faces=np.stack([f1[sel], f2[sel]], axis=1),
        quality=np.minimum(-(n1[sel] * line[sel]).sum(1), (n2[sel] * line[sel]).sum(1)),
    )


def patch_faces(mesh: TriMesh, grasps: Grasps, pad_radius: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Faces under each grasp's two finger pads: within ``pad_radius`` of the contact, plus the contact face."""
    tree = cKDTree(mesh.face_centers())
    return [
        tuple(
            np.unique(np.append(np.asarray(ids, dtype=np.int64), grasps.contact_faces[i][side]))
            for side, ids in enumerate(tree.query_ball_point(grasps.contacts[i], pad_radius))
        )
        for i in range(len(grasps))
    ]


def _area_quantile(scores: np.ndarray, areas: np.ndarray, q: float) -> float:
    """Largest score that at least ``1 - q`` of the area reaches (q = 0: the minimum)."""
    order = np.argsort(scores, kind="stable")
    cum = np.cumsum(areas[order])
    return float(scores[order][min(np.searchsorted(cum, q * cum[-1], side="right"), len(order) - 1)])


def patch_confidence(
    face_scores: np.ndarray, face_areas: np.ndarray, pads: list[tuple[np.ndarray, np.ndarray]], q: float
) -> np.ndarray:
    """Grasp confidence: the score that ``1 - q`` of the area under a pad reaches, for the worse of the two pads.

    An area fraction does not depend on how finely the mesh is triangulated; the minimum over faces does.
    """
    return np.array([min(_area_quantile(face_scores[f], face_areas[f], q) for f in pad) for pad in pads])


def rank_grasps(
    grasps: Grasps,
    strategy: str,
    confidence: np.ndarray | None = None,
    threshold: float = 0.0,
    nms_radius: float = 0.0,
    k_max: int | None = None,
) -> np.ndarray:
    """Indices of the selected grasps, best first.

    ``quality``    antipodal quality only (no certificate; classical/baseline policy).
    ``certified``  keep grasps with confidence >= threshold, then by quality (CANDOR).
    ``confidence`` sort by confidence (ties by quality), no threshold.
    """
    q = grasps.quality
    if strategy == "quality":
        order = np.lexsort((-q,))
    elif strategy == "certified":
        if confidence is None:
            raise ValueError("certified ranking needs a confidence")
        cand = np.where(confidence >= threshold)[0]
        order = cand[np.argsort(-q[cand], kind="stable")]
    elif strategy == "confidence":
        if confidence is None:
            raise ValueError("confidence ranking needs a confidence")
        order = np.lexsort((-q, -confidence))
    else:
        raise ValueError(f"unknown ranking strategy {strategy!r}")
    if nms_radius > 0 and len(order):
        kept: list[int] = []
        for i in order:
            if all(np.linalg.norm(grasps.center[i] - grasps.center[j]) > nms_radius for j in kept):
                kept.append(int(i))
                if k_max is not None and len(kept) >= k_max:
                    break
        order = np.array(kept, dtype=np.int64)
    return order[:k_max] if k_max is not None else order
