"""Dynamic lift test in MuJoCo for synthetic tabletop scenes.

The quasi-static GT check in :mod:`candor.evaluation.grasp` says whether the
fingers would close on real surface in force closure. This test executes the
grasp: a parallel-jaw hand with the planner's gripper dimensions starts at the
pre-grasp pose, approaches, closes with a bounded force and lifts. The hand is
driven by stiff position-controlled slide joints (not teleported), so friction
between fingers and object is resolved with physical velocities.

It needs the scene's analytic object primitives (``scene.json["objects"]``), so
it runs only on the synthetic split; real scans have no simulatable GT.

Object spec: ``{"type": box|cylinder|sphere, "size": MuJoCo half-sizes,
"pos": [3], "R": 3x3 object-to-world, "density"?}``; a ground plane is
``{"type": "plane", "pos": [3]}`` with normal equal to the scene's up vector.
"""

from __future__ import annotations

import numpy as np

from ..camera import rotmat_to_qvec
from ..config import GripperConfig
from ..geometry import rotation_between, unit
from ..grasp import Grasps, _frames


def _vec(v) -> str:
    return " ".join(f"{float(x):.9g}" for x in np.ravel(v))


def _quat(R: np.ndarray) -> str:
    return _vec(rotmat_to_qvec(np.asarray(R, dtype=np.float64)))


def build_mjcf(
    objects: list[dict],
    up: np.ndarray,
    hand_pos: np.ndarray,
    hand_R: np.ndarray,
    g: GripperConfig,
    grip_force: float,
    timestep: float,
) -> str:
    """Scene + hand. The hand frame is the grasp frame (x closing axis, z approach)."""
    up = unit(np.asarray(up, dtype=np.float64))
    fric = f"{g.friction:.4g} 0.01 0.0001"
    items = []
    for i, o in enumerate(objects):
        if o["type"] == "plane":
            R = rotation_between(np.array([0.0, 0.0, 1.0]), up)
            items.append(
                f'<geom name="ground" type="plane" size="0 0 0.05" pos="{_vec(o["pos"])}" '
                f'quat="{_quat(R)}" friction="{fric}" condim="4"/>'
            )
            continue
        R = np.asarray(o.get("R", np.eye(3)), dtype=np.float64)
        items.append(
            f'<body name="obj{i}" pos="{_vec(o["pos"])}" quat="{_quat(R)}"><freejoint/>'
            f'<geom type="{o["type"]}" size="{_vec(o["size"])}" density="{o.get("density", 400.0):.6g}" '
            f'friction="{fric}" condim="4"/></body>'
        )
    tip = g.pad_radius
    half_open = g.max_width / 2
    fx = half_open + g.finger_thickness / 2
    finger = (
        f'type="box" size="{_vec([g.finger_thickness / 2, g.finger_width / 2, g.finger_length / 2])}" '
        f'mass="0.05" friction="{fric}" condim="4"'
    )
    palm = (
        f'type="box" size="{_vec([half_open + g.finger_thickness, g.finger_width / 2, g.palm_depth / 2])}" '
        f'pos="0 0 {tip - g.finger_length - g.palm_depth / 2:.9g}" mass="0.6"'
    )
    arm = 'kp="20000" forcerange="-400 400" forcelimited="true"'
    jaw = f'kp="2000" ctrlrange="0 {half_open:.9g}" forcelimited="true" forcerange="-{grip_force} {grip_force}"'
    return f"""
<mujoco model="candor_lift">
  <option timestep="{timestep}" gravity="{_vec(-9.81 * up)}" cone="elliptic" impratio="10"/>
  <default><geom solref="{2 * timestep:.6g} 1" solimp="0.95 0.99 0.0005"/></default>
  <worldbody>
    {"".join(items)}
    <body name="hand" pos="{_vec(hand_pos)}" quat="{_quat(hand_R)}" gravcomp="1">
      <joint name="hx" type="slide" axis="1 0 0" damping="300"/>
      <joint name="hy" type="slide" axis="0 1 0" damping="300"/>
      <joint name="hz" type="slide" axis="0 0 1" damping="300"/>
      <geom name="palm" {palm}/>
      <body name="finger0" pos="{-fx:.9g} 0 {tip - g.finger_length / 2:.9g}" gravcomp="1">
        <joint name="j0" type="slide" axis="1 0 0" range="0 {half_open:.9g}" damping="20"/>
        <geom {finger}/>
      </body>
      <body name="finger1" pos="{fx:.9g} 0 {tip - g.finger_length / 2:.9g}" gravcomp="1">
        <joint name="j1" type="slide" axis="-1 0 0" range="0 {half_open:.9g}" damping="20"/>
        <geom {finger}/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position joint="hx" {arm}/>
    <position joint="hy" {arm}/>
    <position joint="hz" {arm}/>
    <position joint="j0" {jaw}/>
    <position joint="j1" {jaw}/>
  </actuator>
</mujoco>"""


def lift_test(
    objects: list[dict],
    grasps: Grasps,
    g: GripperConfig,
    up: np.ndarray,
    targets: np.ndarray | None = None,
    lift_height: float = 0.10,
    grip_force: float = 20.0,
    timestep: float = 0.002,
    settle_s: float = 0.3,
    approach_s: float = 0.5,
    close_s: float = 0.6,
    lift_s: float = 1.0,
    hold_s: float = 0.5,
) -> dict[str, np.ndarray]:
    """Execute each grasp in a fresh simulation.

    ``targets`` is the index into ``objects`` that each grasp is meant to lift
    (default: the object nearest the grasp centre).
    Success: the target rises by at least half the
    lift height and stays there through the hold phase. Also returns the
    object's lift and how far the approach pushed it before the jaws closed.
    """
    import mujoco

    up = unit(np.asarray(up, dtype=np.float64))
    n = len(grasps)
    success = np.zeros(n, dtype=bool)
    lifted = np.zeros(n)
    pre_shift = np.zeros(n)
    dynamic = [i for i, o in enumerate(objects) if o["type"] != "plane"]
    if n == 0 or not dynamic:
        return {"success": success, "lift": lifted, "pre_close_shift": pre_shift}
    R_all = _frames(grasps.axis, grasps.approach)

    def steps(seconds: float) -> int:
        return max(round(seconds / timestep), 1)

    for i in range(n):
        R = R_all[i]
        grasp_pos = grasps.center[i]
        pre_pos = grasp_pos - g.approach_distance * grasps.approach[i]
        model = mujoco.MjModel.from_xml_string(build_mjcf(objects, up, pre_pos, R, g, grip_force, timestep))
        data = mujoco.MjData(model)
        bodies = [model.body(f"obj{k}").id for k in dynamic]
        jaw_q = [model.joint(j).qposadr[0] for j in ("j0", "j1")]
        q_open = max((g.max_width - grasps.open_width[i]) / 2, 0.0)
        data.qpos[jaw_q] = q_open
        data.ctrl[3:5] = q_open
        mujoco.mj_forward(model, data)

        for _ in range(steps(settle_s)):
            mujoco.mj_step(model, data)
        if targets is None:
            target = bodies[int(np.argmin(np.linalg.norm(data.xpos[bodies] - grasp_pos, axis=1)))]
        else:
            target = model.body(f"obj{int(targets[i])}").id
        start = data.xpos[target].copy()
        approach = grasp_pos - pre_pos
        for k in range(steps(approach_s)):
            data.ctrl[0:3] = R.T @ (approach * min(1.0, (k + 1) / steps(approach_s)))  # hand-local slide axes
            mujoco.mj_step(model, data)
        pre_shift[i] = np.linalg.norm(data.xpos[target] - start)
        data.ctrl[3:5] = g.max_width / 2
        for _ in range(steps(close_s)):
            mujoco.mj_step(model, data)
        before = data.xpos[target] @ up
        for k in range(steps(lift_s)):
            data.ctrl[0:3] = R.T @ (approach + up * lift_height * min(1.0, (k + 1) / steps(lift_s)))
            mujoco.mj_step(model, data)
        for _ in range(steps(hold_s)):
            mujoco.mj_step(model, data)
        lifted[i] = data.xpos[target] @ up - before
        success[i] = lifted[i] >= 0.5 * lift_height
    return {"success": success, "lift": lifted, "pre_close_shift": pre_shift}
