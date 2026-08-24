# Table R2 — Literature-reported primary results

**Numbers copied from the cited papers; not evaluated on our ScanNet / ETH3D scenes.**
Do **not** put these values in the same numeric columns as Table E0 (Chamfer / contact-band on our protocol).

Machine-readable source: [`docs/adjacent_results.json`](../../../docs/adjacent_results.json).

| Method | Primary setting | Primary reported metric(s) | Source |
|--------|-----------------|----------------------------|--------|
| Van der Merwe et al. (ICRA’20) | PointSDF recon on YCB | IoU ≈ 0.57; Chamfer-L1 ≈ 0.003; Normal Consistency ≈ 0.78 | arXiv:1910.00983 Table I |
| Van der Merwe et al. (ICRA’20) | Real robot Reconstruction-Grasping | ≈ **48%** grasp success (48 attempts for that approach; 96 total across both approaches) | arXiv:1910.00983 / project site |
| GraspFoM | GraspNet-1B grasp (Novel split) | **AP 54.32** (AP0.8 64.01, AP0.4 29.36) | arXiv:2606.08440 Table 1 |
| GraspFoM | GraspNet-1B reconstruction | **CD 2.74** / F1 96.08 / NC 87.18 | arXiv:2606.08440 Table 2 |
| vMF-Contact | Real-world PointNeXt, recon + uncertainty | Success ID **72.7%** / OOD **65.0%**; clearing ID/OOD **88.9%** | arXiv:2411.03591 Table II |
| Phys2Real | T-block push, weight at top | Success **57.1%** vs domain randomization **23%** | arXiv:2510.11689 Table I |
| Phys2Real | T-block push, weight at bottom | Success **100%** vs DR **79%** | arXiv:2510.11689 Table II |
| Phys2Real | Hammer push (SuGaR mesh) | Success **100%**; ≈ **15%** faster completion vs DR | arXiv:2510.11689 Table III / abstract |
| **Ours (this work)** | Shared multi-view scenes (ScanNet / ETH3D / synth) | See **Table E0** (measured Chamfer vs contact-band) | this work |

## Footnote for paper draft

> Adjacent methods report task-specific success on their own datasets and policies. We reproduce their headline numbers here for context only. Head-to-head geometry and contact fidelity under a shared multi-view protocol appear in Table E0 (ours vs 2DGS / SuGaR / TripoSR).
