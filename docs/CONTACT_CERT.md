# Contact-Ready Real2Sim + Honest Observation Certificates

**Thesis (short):** Real2Sim should not look good — it should contact correctly, and admit what it did not see.

**Thesis (defensible — prefer this in paper text):**  
Prior contact-aware reconstruction ([Van der Merwe et al., ICRA’20](https://arxiv.org/abs/1910.00983), [GraspFoM](https://arxiv.org/abs/2606.08440)) and uncertainty-aware grasping / sim-to-real ([vMF-Contact](https://arxiv.org/abs/2411.03591), [Phys2Real](https://arxiv.org/abs/2510.11689)) both rely on **learned confidence coupled to a specific policy or foundation model**. We show that **calibrated, per-face contact-relevant uncertainty is already latent in classical multi-view geometry**, and that exposing it as an **explicit certificate — decoupled from any grasping method** — changes what reconstruction quality should mean for robotics.

**Do not claim** priority on “first contact-aware / uncertainty-aware Real2Sim.” See [CLAIM.md](CLAIM.md) and [RELATED_WORK.md](RELATED_WORK.md).

This package extends COLMAP SfM → PatchMatch MVS → Poisson with:

1. **Honest observation certificates** — per-face scores from multi-view support, MVS density, normal agreement, free-space emptiness. Uncertified faces are not trusted for contact.
2. **Contact-ready assets** — `visual_mesh` vs certified `collision_mesh` + `do_not_contact` cloud (policy-agnostic).
3. **Paper metrics + killer negative control** — visual Chamfer vs contact-band errors; generative fill-in (TripoSR) as the condition that **improves Chamfer but should hurt contact / sim fidelity**.

## Quick start

```bash
bash scripts/run_paper_exps.sh          # synth + ScanNet + Buddha
bash scripts/baselines/run_baselines_parallel.sh  # ours vs 2DGS / SuGaR / TripoSR
```

## Killer experiment checklist

- [ ] Same views → classical mesh + certificates
- [ ] Same views → generative fill-in mesh (TripoSR) and/or unconstrained completion
- [ ] Report **Table E0**: Chamfer (fill-in better) vs support/grasp normal error & resting proxies (fill-in worse on hallucinated contact)
- [ ] Include **Table R1** (capability) + **Table R2** (literature-reported) for Van der Merwe’20, GraspFoM, vMF-Contact, Phys2Real — see [RELATED_WORK.md](RELATED_WORK.md)

## Outputs

| Path | Content |
|------|---------|
| `outputs/contact_cert/` | Certificates + contact assets |
| `outputs/baselines_compare/compare/<scene>/` | Side-by-side PLYs vs 2DGS / SuGaR / TripoSR |

## Python API

```python
from contact_cert import (
    compute_face_certificates,
    build_contact_ready_assets,
    evaluate_contact_ready,
)
```
