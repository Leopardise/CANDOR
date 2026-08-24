# Related work (required distinctions for CoRL / RSS)

**Do not claim:** “nobody has done contact-aware or uncertainty-aware Real2Sim before.”  
Reviewers will refute that in minutes. Use the narrower claim in
[CLAIM.md](CLAIM.md) / [CONTACT_CERT.md](CONTACT_CERT.md).

## Must-cite adjacent work

### 1. Van der Merwe et al. — Learning Continuous 3D Reconstructions for Geometrically Aware Grasping (ICRA 2020)
- **Paper:** [arXiv:1910.00983](https://arxiv.org/abs/1910.00983) · [IEEE](https://doi.org/10.1109/icra40945.2020.9196981)
- **What they do:** Learned continuous SDF (PointSDF) from partial views; reconstruction is *coupled* into grasp success scoring and collision-constrained continuous grasp optimization.
- **How we differ:** Their geometry prior is a **learned** reconstruction tied to a **specific grasp optimizer**. We expose **calibrated per-face certificates from classical multi-view geometry**, as a **policy-agnostic** asset property — not a grasp network embedding.

### 2. GraspFoM — Reconstruction-Driven Robotic Grasping with 3D Foundation Priors
- **Paper:** [arXiv:2606.08440](https://arxiv.org/abs/2606.08440) · [project](https://annike-val.github.io/GraspFoM/)
- **What they do:** Shared 3D foundation latent (SAM3D) for joint reconstruction + continuous 6-DoF grasp diffusion; reconstruction-aware scorer feeds grasp supervision back into the latent.
- **How we differ:** Contact/geometry signals are **learned foundation priors coupled to grasping**. We do **not** train a grasp model; we certify which faces of a classical mesh are observation-supported for *any* downstream contact consumer (sim collision, planning, grasp, etc.).

### 3. vMF-Contact — Uncertainty-aware Evidential Learning for Probabilistic Contact-grasp (2024)
- **Paper:** [arXiv:2411.03591](https://arxiv.org/abs/2411.03591)
- **What they do:** Evidential / von Mises–Fisher modeling of directional grasp uncertainty (aleatoric + epistemic) for contact grasps in clutter; auxiliary point reconstruction improves features.
- **How we differ:** Uncertainty is **over grasp directions / contact grasps**, learned for that task. Ours is **over mesh faces** (support × MVS density × free-space), decoupled from grasp parameterization.

### 4. Phys2Real — Uncertainty-Aware Sim-to-Real Manipulation (ICRA-era; arXiv:2510.11689)
- **Paper:** [arXiv:2510.11689](https://arxiv.org/abs/2510.11689) · [project](https://phys2real.github.io/)
- **What they do:** Real→sim mesh via **3DGS + SuGaR**; uncertainty over **physical parameters** (e.g. CoM) via VLM priors + interactive ensemble fusion for RL policies.
- **How we differ:** They treat geometry reconstruction as a (often completed) asset, then put uncertainty on **dynamics parameters** for a **conditioned policy**. We put uncertainty on **geometry itself** (what was actually seen), and ask whether visual/geo metrics correlate with contact fidelity — independent of any RL/VLM loop.

## Table R1 — Capability matrix

Canonical copy: [`experiments/paper/tables/R1_capability.md`](../experiments/paper/tables/R1_capability.md).

| Method | Uncertainty source | Coupled to policy / FM? | Classical multi-view cert? | Isolates Chamfer↑ vs contact↓? |
|--------|--------------------|-------------------------|----------------------------|--------------------------------|
| Van der Merwe’20 | learned SDF / grasp success | yes (grasp opt) | no | no |
| GraspFoM | foundation recon + grasp scorer | yes (grasp diffusion) | no | no |
| vMF-Contact | evidential vMF on grasp dirs | yes (contact grasp) | no | no |
| Phys2Real | VLM+ensemble on **dynamics** (CoM) | yes (RL); geo via SuGaR | no | no |
| **Ours** | multi-view support × MVS × free-space | **no** | **yes** | **yes** (TripoSR neg. control) |
| 2DGS / SuGaR / TripoSR | n/a or fill-in | n/a | no | TripoSR = E0 negative control |

## Table R2 — Literature-reported numbers (not re-run)

Canonical copy: [`experiments/paper/tables/R2_literature_reported.md`](../experiments/paper/tables/R2_literature_reported.md) · JSON: [`adjacent_results.json`](adjacent_results.json).

Headline figures only — **do not** merge into Table E0 Chamfer/contact columns:

| Method | Primary reported result (from paper) |
|--------|--------------------------------------|
| Van der Merwe’20 | YCB PointSDF IoU≈0.57; real Reconstruction-Grasping ≈48% |
| GraspFoM | GraspNet Novel AP **54.32**; recon CD **2.74** / F1 96.08 |
| vMF-Contact | Real recon+unc success ID **72.7%** / OOD **65.0%**; clearing **88.9%** |
| Phys2Real | T-block top **57%** vs DR 23%; bottom **100%** vs DR 79%; hammer ~15% faster |
| Ours | See **Table E0** (measured on our protocol) |

## Other nearby lines (cite briefly)

| Line | Example | Distinction |
|------|---------|-------------|
| Photoreal Real2Sim (GS+mesh hybrids) | Re³Sim, VR-Robo, SplatSim, TwinAligner | Optimize appearance + usable mesh; rarely isolate Chamfer↑ vs contact↓ |
| Generative / feedforward I2-3D | TripoSR, InstantMesh | Invent unobserved geometry — our killer negative control |
| Classical SfM/MVS+Poisson | COLMAP, OpenMVS, Screened Poisson | Strong geometry; no contact-relevant certificate API |

## Positioning sentence (paste into intro)

> Prior contact-aware reconstruction (Van der Merwe et al., GraspFoM) and uncertainty-aware grasping / sim-to-real (vMF-Contact, Phys2Real) both rely on **learned confidence signals coupled to a specific downstream policy or foundation model**. We instead show that **calibrated, per-face contact-relevant uncertainty is already latent in classical multi-view geometric pipelines** — and that exposing it as an **explicit certificate, decoupled from any particular grasping method**, changes what “reconstruction quality” should mean for robotics.
