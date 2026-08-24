# Claim (defensible — use this wording)

## Forbidden (false / desk-reject bait)

> ~~Nobody has done contact-aware or uncertainty-aware Real2Sim before.~~

## Required claim

> Prior contact-aware reconstruction (Van der Merwe et al., GraspFoM) and
> uncertainty-aware grasping (vMF-Contact, Phys2Real) both rely on **learned
> confidence signals coupled to a specific downstream policy or foundation
> model**. We instead show that **calibrated, per-face contact-relevant
> uncertainty is already latent in classical multi-view geometric pipelines** —
> and that exposing it as an **explicit certificate, decoupled from any
> particular grasping method**, changes what “reconstruction quality” should
> mean for robotics.

## Killer experiment (must run / report)

**Question:** Does looking better correlate with contacting better?

| Condition | Typical Chamfer / visual | Contact / sim2real |
|-----------|--------------------------|--------------------|
| Classical MVS + Poisson (observed only) | worse / holes | honest contact on certified faces |
| Generative fill-in (e.g. TripoSR) or unconstrained completion | **better Chamfer** | **worse / brittle contact** on hallucinated regions |

Adjacent end-to-end papers optimize their own pipeline and **do not isolate** this correlation as a standalone question. That isolation is our evidence that **decoupling** certificates from policy learning matters.

## Contributions (narrow, real)

1. **Honest certificates** from classical multi-view evidence (support, MVS density, normals, free-space) — not a learned grasp/VLM confidence head.
2. **Contact-ready asset split:** visual mesh vs certified collision / do-not-contact — policy-agnostic.
3. **Metric protocol:** visual Chamfer vs contact-band normal/position error; certificate precision vs GT visibility; **generative fill-in as negative control** for the Chamfer–contact mismatch.

## Evidence tables (do not merge)

| Table | Role | Where |
|-------|------|--------|
| **R1** | Capability matrix — learned+coupled vs classical+decoupled | [RELATED_WORK.md](RELATED_WORK.md), [experiments/paper/tables/R1_capability.md](../experiments/paper/tables/R1_capability.md) |
| **R2** | Literature-reported headline numbers (from papers, not re-run) | [experiments/paper/tables/R2_literature_reported.md](../experiments/paper/tables/R2_literature_reported.md), [adjacent_results.json](adjacent_results.json) |
| **E0** | Measured Chamfer vs contact on **our** shared views (ours / 2DGS / SuGaR / TripoSR) | `outputs/baselines_compare/compare/TABLE.md` via `scripts/baselines/06_collect_compare.py` |

Van der Merwe / GraspFoM / vMF-Contact / Phys2Real appear in **R1+R2 only**. Putting their grasp % in E0 Chamfer columns is incomparable and reviewer-bait.

See [RELATED_WORK.md](RELATED_WORK.md) for mandatory citations and distinctions.
