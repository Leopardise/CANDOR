"""Ground-truth verification of planned grasps (downstream task evaluation).

Every grasp planned on a reconstruction is replayed on the ground-truth mesh
with the same gripper model used for planning:

1. the gripper, including its straight-line approach sweep, must not intersect
   the GT surface at the planned pose               (else ``collision``);
2. closing the jaws along the planned axis, both finger pads must touch GT
   surface before the jaws meet                      (else ``no_contact``: the
   grasp targeted geometry that does not exist, i.e. a hallucination);
3. the two resulting GT contacts must be in force closure under the gripper's
   friction coefficient                              (else ``no_force_closure``).

A grasp that passes all three is a ``success``. This is a quasi-static
geometric check; :mod:`candor.evaluation.physics` adds a dynamic lift test for
synthetic tabletop scenes.
"""

from __future__ import annotations

import numpy as np

from ..config import GripperConfig
from ..grasp import Grasps, close_jaws, force_closure, gripper_collides, rank_grasps
from ..raycast import RayCaster
from .confidence import auroc, average_precision

REASONS = ("success", "collision", "no_contact", "no_force_closure")


def verify_grasps(gt_caster: RayCaster, grasps: Grasps, g: GripperConfig) -> dict[str, np.ndarray]:
    """Per-grasp GT outcome: ``reason`` index into :data:`REASONS` and contact error."""
    n = len(grasps)
    reason = np.zeros(n, dtype=np.int8)
    contact_err = np.full(n, np.nan)
    if n == 0:
        return {"reason": reason, "success": reason == 0, "contact_err": contact_err}
    coll = gripper_collides(gt_caster, grasps.center, grasps.axis, grasps.approach, grasps.open_width, g)
    reason[coll] = 1
    todo = np.where(~coll)[0]
    if len(todo):
        sub = grasps.subset(todo)
        jaw = close_jaws(gt_caster, sub, g)
        touched = jaw["touched0"] & jaw["touched1"] & (jaw["travel0"] + jaw["travel1"] < sub.open_width)
        fc = force_closure(jaw["point0"], jaw["point1"], jaw["normal0"], jaw["normal1"], g.friction)
        reason[todo[~touched]] = 2
        reason[todo[touched & ~fc]] = 3
        err = 0.5 * (
            np.linalg.norm(jaw["point0"] - sub.contacts[:, 0], axis=1)
            + np.linalg.norm(jaw["point1"] - sub.contacts[:, 1], axis=1)
        )
        contact_err[todo[touched]] = err[touched]
    return {"reason": reason, "success": reason == 0, "contact_err": contact_err}


def policy_metrics(
    grasps: Grasps,
    outcome: dict[str, np.ndarray],
    strategy: str,
    confidence: np.ndarray | None,
    threshold: float,
    nms_radius: float,
    topk: tuple[int, ...],
) -> dict:
    """Success of the grasps a policy would execute, best first.

    ``abstain`` is True when the policy selects nothing (for CANDOR: no grasp
    whose both pads lie on certified surface). ``success_at_k`` is the success
    rate among the top-k selected grasps (NaN when abstaining);
    ``any_success_at_k`` whether at least one of them succeeds. Because
    ``success_at_k`` is undefined on abstention, comparing it between policies
    would drop exactly the scenes the cautious policy declined. The two rates
    below are defined on every scene: ``yield_at_1`` (first grasp executed and
    successful) and ``failure_at_1`` (first grasp executed and failed);
    yield + failure + abstain = 1.
    """
    order = rank_grasps(grasps, strategy, confidence, threshold, nms_radius, k_max=max(topk) if topk else None)
    succ = outcome["success"][order]
    out: dict = {
        "strategy": strategy,
        "n_candidates": len(grasps),
        "n_selected": len(order),
        "abstain": bool(len(order) == 0),
    }
    for k in topk:
        top = succ[:k]
        out[f"success_at_{k}"] = float(top.mean()) if len(top) else float("nan")
        out[f"any_success_at_{k}"] = bool(top.any()) if len(top) else False
    out["yield_at_1"] = float(succ[0]) if len(order) else 0.0
    out["failure_at_1"] = float(not succ[0]) if len(order) else 0.0
    sel_reason = outcome["reason"][order]
    for i, name in enumerate(REASONS[1:], start=1):
        out[f"frac_{name}"] = float(np.mean(sel_reason == i)) if len(order) else float("nan")
    return out


def object_policy_metrics(
    grasps: Grasps,
    outcome: dict[str, np.ndarray],
    targets: np.ndarray,
    objects: np.ndarray,
    strategy: str,
    confidence: np.ndarray | None,
    threshold: float,
) -> tuple[dict, np.ndarray]:
    """One pick per object: the policy's best grasp on it, or abstain. Metrics are means over objects.

    ``targets`` assigns every grasp to the GT object nearest to its centre; it defines the
    task ("pick object o") identically for all policies and is never shown to them.
    Also returns the chosen grasp index per object (-1 = abstained).
    """
    chosen = np.full(len(objects), -1, dtype=np.int64)
    for i, obj in enumerate(objects):
        idx = np.where(targets == obj)[0]
        conf = confidence[idx] if confidence is not None else None
        order = rank_grasps(grasps.subset(idx), strategy, conf, threshold, k_max=1)
        if len(order):
            chosen[i] = idx[order[0]]
    done = chosen[chosen >= 0]
    acted, succ, reason = chosen >= 0, outcome["success"][done], outcome["reason"][done]
    out = {
        "strategy": strategy,
        "n_objects": len(objects),
        "abstain": float(np.mean(~acted)),
        "yield_at_1": float(succ.sum() / len(objects)),
        "failure_at_1": float((~succ).sum() / len(objects)),
        "success_at_1": float(succ.mean()) if len(done) else float("nan"),
    }
    for i, name in enumerate(REASONS[1:], start=1):
        out[f"frac_{name}"] = float(np.mean(reason == i)) if len(done) else float("nan")
    return out, chosen


def grasp_confidence_metrics(confidence: np.ndarray, outcome: dict[str, np.ndarray], threshold: float | None) -> dict:
    """How well a grasp-level confidence predicts GT success over all candidates."""
    succ = outcome["success"]
    out = {
        "n": len(succ),
        "base_success_rate": float(succ.mean()) if len(succ) else float("nan"),
        "ap": average_precision(confidence, succ) if len(succ) else float("nan"),
        "auroc": auroc(confidence, succ) if len(succ) else float("nan"),
    }
    if threshold is not None and len(succ):
        sel = confidence >= threshold
        out["coverage_at_threshold"] = float(sel.mean())
        out["success_at_threshold"] = float(succ[sel].mean()) if sel.any() else float("nan")
        out["hallucinated_contact_rate_at_threshold"] = (
            float(np.mean(outcome["reason"][sel] == 2)) if sel.any() else float("nan")
        )
    return out
