# E0 results (honest, measured)

Protocol: shared multi-view RGB → mesh → Chamfer to GT + contact metrics (support angle, resting tilt).  
**Not** literature grasp % — see `experiments/paper/tables/R2_literature_reported.md`.

**Source of truth:** `outputs/baselines_compare/compare/TABLE.md` (regenerated from `compare/all_metrics.json` via `scripts/baselines/06_collect_compare.py`).

**Run status:** Full portable E0 finished **2026-08-04** (~08:49 IST table refresh). GPUs idle; no jobs relaunched for this summary.

---

## Full E0 — 60 scenes × 4 methods

| Split | Scenes | Notes |
|---|---:|---|
| ETH3D | 20 | COLMAP≥12 + GT where available |
| ScanNet | 30 | Prepared GT-mesh scenes (`scene0000_00` … `scene0013_01`) |
| Replica | 10 | Prepared GT-mesh scenes |
| **Total** | **60** | 240 method×scene cells |

### Completion

| | Count |
|---|---:|
| Meshes produced (any method) | **219 / 240** |
| Scenes with all 4 methods | **54 / 60** |

### Known gaps (not re-run here)

| Issue | Scenes / cells |
|---|---|
| No COLMAP / sparse recon (all 4 methods skipped) | `eth3d_cables_4`, `eth3d_desk_2`, `eth3d_large_loop_2`, `eth3d_reflective_2`, `eth3d_table_2` |
| 2DGS TSDF empty (0-vertex mesh) | `eth3d_lamp` only — ours / SuGaR / TripoSR still have meshes |

---

## Aggregate metrics (completed cells only)

Means over scenes with `mesh=Y` and finite Chamfer in `TABLE.md`.

### All datasets (55 ours, 54 2dgs, 55 sugar, 55 triposr meshes)

| method | mean visual Chamfer ↓ | mean support∠ ↓ | mean resting tilt ↓ | Chamfer wins* | support∠ wins* |
|---|---:|---:|---:|---:|---:|
| **ours** | **0.027** | **26.4°** | 5.4° | **44 / 55** | **53 / 55** |
| triposr | 0.058 | 46.8° | 11.5° | 5 / 55 | 2 / 55 |
| 2dgs | 0.164 | 56.4° | 4.9° | 1 / 55 | 0 / 55 |
| sugar | 1.083 | 55.6° | 12.4° | 5 / 55 | 0 / 55 |

\*Per-scene argmin among methods with a mesh (55 scenes with ≥2 meshes; **54** scenes with all four).

**Headline (full E0):** **Ours dominates support angle globally** (53/55 scene wins; next-best TripoSR 2/55). Mean support∠ **26°** vs **≥47°** for baselines. Chamfer is split by domain: **ScanNet + Replica strongly favor ours**; on **ETH3D**, TripoSR/SuGaR often win visual Chamfer while **ours still wins most support∠**.

### Per-dataset breakdown

| split | method | n | Chamfer ↓ | support∠ ↓ | tilt ↓ | Chamfer wins | support wins |
|---|---|---:|---:|---:|---:|---:|---:|
| **ETH3D** | ours | 15 | 0.083 | **43.8°** | 17.9° | 4 / 15 | **13 / 15** |
| | sugar | 15 | **0.061** | 55.9° | 10.4° | **5 / 15** | 0 |
| | triposr | 15 | 0.068 | 54.3° | 16.7° | **5 / 15** | 2 |
| | 2dgs | 14 | 0.088 | 55.5° | 11.1° | 1 / 14 | 0 |
| **ScanNet** | **ours** | 30 | **0.0045** | **19.5°** | 0.59° | **30 / 30** | **30 / 30** |
| | triposr | 30 | 0.051 | 46.0° | 11.4° | 0 | 0 |
| | 2dgs | 30 | 0.194 | 55.8° | 2.8° | 0 | 0 |
| | sugar | 30 | 1.49 | 55.0° | 13.9° | 0 | 0 |
| **Replica** | **ours** | 10 | **0.012** | **21.3°** | 0.99° | **10 / 10** | **10 / 10** |
| | triposr | 10 | 0.067 | 37.9° | 4.4° | 0 | 0 |
| | 2dgs | 10 | 0.182 | 59.1° | 2.6° | 0 | 0 |
| | sugar | 10 | 1.39 | 56.8° | 11.2° | 0 | 0 |

On **14 ETH3D scenes with all four meshes** (excludes five COLMAP failures; lamp counts as all-four for Chamfer/support except 2DGS): Chamfer wins — sugar 5, triposr 5, ours 3, 2dgs 1; support∠ — **ours 12**, triposr 2.

---

## Smoke pilot (superseded)

Early **3-scene** smoke (Aug 3) matched the same pattern: TripoSR/SuGaR could win Chamfer on ETH3D boxes/dino; **ours won support∠ on all three**. Full numbers are subsumed by the table above (`eth3d_boxes`, `eth3d_dino`, `scannet_scene0000_00`).

---

## Caveats (unchanged intent)

- ETH3D GT = fused depth + COLMAP scale alignment.
- TripoSR is single-view + ICP to GT (`align.json` fitness); generative negative control, not a multi-view peer.
- ScanNet / Replica **SuGaR** mean Chamfer is large (scale / alignment sensitivity) — meshes are real outputs, not placeholders.
- SuGaR PATH bug was fixed mid-campaign; duplicate contaminated meshes were removed and retrained (unique `mesh.ply` per scene).

R2 literature numbers stay separate: `experiments/paper/tables/R2_literature_reported.md`. Claim framing: `docs/CLAIM.md`.
