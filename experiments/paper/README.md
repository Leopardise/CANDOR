# Paper experiments — Contact-Ready + Honest Certificates

## Claim (use verbatim spirit)

Prior contact-aware reconstruction (Van der Merwe et al., GraspFoM) and
uncertainty-aware grasping (vMF-Contact, Phys2Real) both rely on **learned
confidence signals coupled to a specific downstream policy or foundation model**.
We instead show that **calibrated, per-face contact-relevant uncertainty is
already latent in classical multi-view geometric pipelines** — and that exposing
it as an **explicit certificate, decoupled from any particular grasping method**,
changes what “reconstruction quality” should mean for robotics.

Full related-work distinctions: [`docs/RELATED_WORK.md`](../../docs/RELATED_WORK.md),
[`docs/CLAIM.md`](../../docs/CLAIM.md).

## Three evidence tables (do not merge)

| Table | Role | File |
|-------|------|------|
| **R1** | Capability matrix (learned+coupled vs classical+decoupled) | [`tables/R1_capability.md`](tables/R1_capability.md) |
| **R2** | Literature-reported headline numbers (from papers; not re-run) | [`tables/R2_literature_reported.md`](tables/R2_literature_reported.md) · [`docs/adjacent_results.json`](../../docs/adjacent_results.json) |
| **E0** | Measured Chamfer vs contact on **our** shared views | `outputs/baselines_compare/compare/TABLE.md` |

- Put Van der Merwe / GraspFoM / vMF-Contact / Phys2Real in **R1 + R2**.
- Put ours / 2DGS / SuGaR / TripoSR measured metrics in **E0 only**.
- Never put adjacent grasp % in the same numeric columns as E0 Chamfer/contact.

## Killer experiment (E0 — **DONE**)

**Does looking better correlate with contacting better?**

1. Classical COLMAP/MVS/Poisson (+ certificates) on shared views  
2. Generative fill-in (official TripoSR) / unconstrained mesh completion on the same capture  
3. Table E0: Chamfer / geo vs contact-band normal error, resting tilt, certified vs uncertified regions  

**Measured story (Aug 2026):** TripoSR/SuGaR can win **visual Chamfer** on ETH3D; **ours wins support∠ on 53/55 scenes** globally and **sweeps ScanNet + Replica** on both metrics. See [E0_RESULTS.md](../../outputs/baselines_compare/E0_RESULTS.md).

| Split | Scenes | Meshes | All-4 complete |
|-------|--------|--------|----------------|
| ETH3D | 20 (15 runnable) | 59/80 | 14 |
| ScanNet | 30 | 120/120 | 30 |
| Replica | 10 | 40/40 | 10 |
| **Total** | **60** | **219/240** | **54** |

```bash
python scripts/baselines/06_collect_compare.py   # refresh compare/TABLE.md
```

## Other experiments

### E1 — Synthetic GT
Incomplete orbit → visible-only Poisson → certificate AP/F1 vs GT visibility; support-band errors all / cert / uncert.

```bash
python scripts/13_make_synth_gt.py --out_dir outputs/contact_cert/paper/synth_gt
```

### E2 — ScanNet GT geometry + ETH3D real RGB
```bash
python scripts/14_scannet_contact_gt.py
bash scripts/baselines/run_baselines_parallel.sh
```

### E3 — Buddha real capture (proxies; no mesh GT)
```bash
bash scripts/run_contact_cert_buddha.sh
```

## Publication readiness (2026-08-20)

### Ready to write / submit with

| Evidence | Status |
|----------|--------|
| **E0** — 60×4 measured bake-off | **Done** — 219/240 meshes; TABLE + E0_RESULTS |
| **R1** capability matrix | Done — `tables/R1_capability.md` |
| **R2** literature-reported | Done — `tables/R2_literature_reported.md` |
| **E1** synthetic certificate calibration | Done — 6 shapes, AP/F1 in `outputs/contact_cert/paper/synth_gt/` |
| **E3** real Buddha (no GT mesh) | Done — certified fraction + collision eval |
| Claim framing + related work | Done — `docs/CLAIM.md`, `docs/RELATED_WORK.md` |
| Honest failure reporting | 5 ETH3D SfM excludes + 2DGS lamp documented |

### Before submission — still needed

- [ ] **Paper draft** (LaTeX) with R1 / R2 / E0 tables and figure panels from `compare/<scene>/`
- [ ] **ETH3D framing:** do not claim global Chamfer SOTA — lead with **support∠** and ScanNet/Replica sweeps; ETH3D is the TripoSR/SuGaR Chamfer vs contact mismatch story
- [ ] **SuGaR scale note:** large ScanNet/Replica Chamfer for SuGaR is real output — explain alignment / scale sensitivity in text
- [ ] **TripoSR caveat:** single-view + ICP negative control, not multi-view peer
- [ ] Related-work citation checklist below (Van der Merwe, GraspFoM, vMF-Contact, Phys2Real)
- [ ] Optional strengtheners: ScanNet++ (needs fresh token); E2 certificate eval on more than `scene0000_00`; qualitative figure grid

**Verdict:** **Experiments are sufficient for a CoRL/RSS-style submission** on the decoupled-certificate + Chamfer–contact mismatch claim. Remaining work is **writing, figures, and careful claim wording** — not more GPU runs unless you want ScanNet++ or expanded E2.

## Related-work citation checklist (desk-reject insurance)

- [ ] Van der Merwe et al., ICRA 2020 (continuous recon for geometrically aware grasping)
- [ ] GraspFoM (arXiv:2606.08440)
- [ ] vMF-Contact (arXiv:2411.03591)
- [ ] Phys2Real (arXiv:2510.11689)
- [ ] Clear “learned+coupled vs classical+decoupled certificate” paragraph
- [ ] Draft includes **Table R1** (capability) and **Table R2** (literature-reported)
- [ ] Draft includes **Table E0** (Chamfer vs contact; TripoSR negative control)
