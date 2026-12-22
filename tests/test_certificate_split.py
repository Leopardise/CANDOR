import numpy as np
import trimesh

from candor.camera import orbit_cameras
from candor.certificate import Evidence, compute_certificate
from candor.config import CertificateConfig, SplitConfig
from candor.geometry import TriMesh, merge_meshes
from candor.raycast import RayCaster
from candor.split import boundary_faces, split_assets


def _scene(scale: float = 1.0):
    box = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    box.apply_translation([0, 0, 0.05])
    ground = TriMesh(
        np.array([[-0.4, -0.4, 0], [0.4, -0.4, 0], [0.4, 0.4, 0], [-0.4, 0.4, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]])
    )
    gt = merge_meshes([TriMesh(box.vertices, box.faces), ground])
    gt = TriMesh(gt.vertices * scale, gt.faces)
    cams = orbit_cameras(
        np.array([0, 0, 0.05]) * scale,
        0.5 * scale,
        np.array([0, 0, 1.0]),
        16,
        160,
        120,
        50.0,
        yaw_span_deg=220,
        pitch_deg=(25.0, 50.0),
    )
    caster = RayCaster(gt)
    depth_maps, pts, nrm = {}, [], []
    for cam in cams:
        depth, face = caster.render_depth(cam, step=1)
        depth_maps[cam.name] = depth
        dirs, dz, _ = cam.pixel_rays(1)
        m = depth.reshape(-1) > 0
        pts.append(cam.center + dirs[m] * (depth.reshape(-1)[m] / dz[m])[:, None])
        n = gt.face_normals()[face.reshape(-1)[m]]
        nrm.append(n)
    ev = Evidence(cams, np.concatenate(pts)[::3], np.concatenate(nrm)[::3], depth_maps)
    # a hallucinated slab floating in observed free space above the ground
    slab = trimesh.creation.box(extents=[0.08, 0.08, 0.01])
    slab.apply_translation([0.2, 0.0, 0.15])
    slab_mesh = TriMesh(np.asarray(slab.vertices) * scale, slab.faces)
    return gt, slab_mesh, ev


def test_certificate_certifies_observed_and_rejects_hallucination():
    gt, slab, ev = _scene()
    cfg = CertificateConfig()
    mesh = merge_meshes([gt, slab])
    cert = compute_certificate(mesh, ev, cfg)
    is_slab = np.arange(mesh.n_faces) >= gt.n_faces
    assert cert.score[is_slab].max() == 0.0
    # faces seen against the ground are contradicted by it; faces seen only against empty
    # background have no depth evidence either way (and no support)
    assert np.median(cert.components["freespace"][is_slab]) > 0.5
    assert cert.components["n_observed"][is_slab].max() == 0
    top = gt.face_normals()[:, 2] > 0.9  # box top and ground: seen by every camera
    assert cert.certified[: gt.n_faces][top].mean() > 0.9


def test_view_gate_blocks_certification_without_views():
    """The unseen underside of a thin plate: dense, normal-consistent evidence, zero views."""
    gt, _, ev = _scene()
    # a small patch just under the most densely observed piece of ground
    ground = ev.points[np.abs(ev.points[:, 2]) < 1e-6]
    counts = ev.tree.query_ball_point(ground, r=3 * ev.spacing, return_length=True)
    cx, cy, _ = ground[np.argmax(counts)]
    h, z = ev.spacing, -0.5 * ev.spacing
    verts = np.array([[cx - h, cy - h, z], [cx + h, cy - h, z], [cx + h, cy + h, z], [cx - h, cy + h, z]])
    underside = TriMesh(verts, np.array([[0, 2, 1], [0, 3, 2]]))  # normals point down, away from every camera
    mesh = merge_meshes([gt, underside])
    is_under = np.arange(mesh.n_faces) >= gt.n_faces
    gated = compute_certificate(mesh, ev, CertificateConfig())
    ungated = compute_certificate(mesh, ev, CertificateConfig(require_min_views=False))
    assert (gated.components["n_observed"][is_under] == 0).all()
    assert ungated.certified[is_under].all()  # density + normal alone reach w_d + w_n = 0.5 >= tau
    assert not gated.certified[is_under].any()
    k = gated.components["n_observed"]
    assert (k[gated.certified] >= CertificateConfig().min_support_views).all()


def test_certificate_is_scale_free():
    cfg = CertificateConfig()
    a_gt, a_slab, a_ev = _scene(1.0)
    b_gt, b_slab, b_ev = _scene(10.0)
    a = compute_certificate(merge_meshes([a_gt, a_slab]), a_ev, cfg).score
    b = compute_certificate(merge_meshes([b_gt, b_slab]), b_ev, cfg).score
    assert np.mean(np.abs(a - b)) < 0.02


def test_split_subset_guarantee_and_abstain():
    gt, slab, ev = _scene()
    mesh = merge_meshes([gt, slab])
    cert = compute_certificate(mesh, ev, CertificateConfig())
    split = split_assets(mesh, cert.certified, SplitConfig(min_certified_faces=1), ev.spacing)  # coarse test mesh
    assert split.report["status"] == "ok"
    assert split.report["guarantee"]["holds"] and split.report["guarantee_tol"] == 0.0
    assert split.collision.n_faces == cert.certified.sum()
    assert split.report["n_uncertified_faces_added_by_hole_closing"] == 0
    none = split_assets(mesh, np.zeros(mesh.n_faces, bool), SplitConfig(), ev.spacing)
    assert none.report["status"] == "abstain" and none.collision.is_empty


def test_boundary_faces():
    quad = TriMesh(np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0.0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    assert boundary_faces(quad.faces).all()
    box = trimesh.creation.box()
    assert not boundary_faces(np.asarray(box.faces)).any()
