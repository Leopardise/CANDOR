# Table R1 — Capability matrix (desk-reject insurance)

Axes match the defensible claim in [`docs/CLAIM.md`](../../../docs/CLAIM.md).
This is a **positioning** table, not a numeric bake-off.

| Method | Uncertainty source | Coupled to policy / foundation model? | Classical multi-view certificate? | Isolates Chamfer↑ vs contact↓? |
|--------|--------------------|---------------------------------------|-----------------------------------|--------------------------------|
| Van der Merwe et al. (ICRA’20) | learned SDF / grasp success head | yes (continuous grasp optimization) | no | no |
| GraspFoM | foundation recon + grasp scorer | yes (grasp diffusion) | no | no |
| vMF-Contact | evidential vMF on grasp directions | yes (contact-grasp detector) | no | no |
| Phys2Real | VLM + ensemble on **dynamics** (e.g. CoM) | yes (RL policy); geometry via SuGaR | no (geometry mostly completed) | no |
| **Ours (contact certificates)** | multi-view support × MVS density × free-space | **no** (policy-agnostic) | **yes** | **yes** (TripoSR negative control) |
| 2DGS / SuGaR | n/a (appearance + mesh export) | n/a | no | no (geometry baselines only) |
| TripoSR (generative fill-in) | n/a (hallucinated completion) | n/a | no | **negative control** in Table E0 |

**Reading the claim:** adjacent work uses **learned confidence coupled to a specific policy or foundation model**. We expose **calibrated per-face uncertainty latent in classical multi-view geometry** as an **explicit certificate**, decoupled from any grasping method.
