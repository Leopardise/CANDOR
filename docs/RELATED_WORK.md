# Related work and positioning

## What is *not* claimed

Visibility, free-space and multi-view support cues are old. They are the
basis of visibility-based surface reconstruction, and stereo confidence
measures have been compared systematically. The paper does not claim the cues
as new, and does not claim to be the first uncertainty-aware reconstruction
for grasping.

## What is claimed

1. **A verifiable contact interface.** A per-face certificate turns the
   cues into a collision asset with a checked property: every triangle of
   M_c is observation-supported. A do-not-contact set covers the rest. The
   certificate applies unchanged to any mesh (2DGS, SuGaR) as a plug-in.
2. **An evaluation of confidence for contact.** It measures whether a
   per-face confidence predicts *geometric accuracy* (not only visibility)
   and *grasp outcome* on ground truth. The certificate is compared at matched
   coverage with view count, distance to the MVS cloud, Poisson density,
   bootstrap-Poisson disagreement, Bayes' Rays, VGGT confidence, and term ablations.

## Nearest lines of work

| Line | Representative work | Relation |
|---|---|---|
| Visibility-based surface reconstruction | Labatut et al., ICCV 2007; Jancosek & Pajdla, CVPR 2011 and "Exploiting visibility information in surface reconstruction to preserve weakly supported surfaces", 2014 | Free-space / visibility used to *build* a surface (graph cut over a Delaunay tetrahedralisation), keeping weakly supported surfaces. CANDOR uses the same evidence *after* reconstruction to decide which faces may be touched. COLMAP's Delaunay mesher is run as a baseline, with and without the certificate. |
| Stereo / MVS confidence measures | Hu & Mordohai, TPAMI 2012; COLMAP geometric consistency (Schönberger et al., ECCV 2016) | Per-pixel confidence of depth estimates. CANDOR aggregates per-view depth agreement per *mesh face*, including faces Poisson created with no depth support. |
| Uncertainty for grasping over shape completion | Lundell, Verdoja & Kyrki, IROS 2019 (MC-dropout shape completion); Van der Merwe et al., ICRA 2020 | Learned completion with uncertainty, sampled and passed to a grasp planner. CANDOR does not complete shape: it marks what was not observed and abstains there. |
| Post-hoc, training-free uncertainty for neural fields | Goli et al., Bayes' Rays, CVPR 2024 | Perturbation-based spatial uncertainty for a trained NeRF. Run with its official code and compared on the same faces. `bootstrap_poisson` is the analogous perturbation baseline for the classical pipeline. |
| Learned reconstruction confidence | Wang et al., VGGT, CVPR 2025 | Per-pixel confidence of a feed-forward model. Transferred to the faces each view sees and compared. |
| Learned confidence coupled to a grasp model | vMF-Contact (arXiv:2411.03591); GraspFoM (arXiv:2606.08440) | Uncertainty over grasp directions or a foundation latent, trained with the grasp model. CANDOR's score is policy-agnostic and per face. Not run: they give no confidence for the faces of a given mesh. |
| Real2Sim with uncertainty on dynamics | Phys2Real (arXiv:2510.11689) | Uncertainty on physical parameters; geometry from 3DGS + SuGaR is taken as given. CANDOR targets the geometry. |
| Mesh extraction from Gaussian splatting | 2DGS (Huang et al., SIGGRAPH 2024); SuGaR (Guédon & Lepetit, CVPR 2024) | Baselines, run from the same images and poses. |
| Single-image generative reconstruction | TripoSR (Tochilkin et al., 2024) | Negative control: plausible geometry that was never observed. |
| Selective prediction and calibration | Geifman & El-Yaniv, NeurIPS 2017; Geifman et al., ICLR 2019 (AURC, E-AURC); Guo et al., ICML 2017 (ECE); Ilg et al., ECCV 2018 (sparsification) | Source of the confidence metrics. |

## One-paragraph positioning (for the introduction)

> Visibility and free-space reasoning are standard tools for *building*
> surfaces from multi-view stereo. Learned shape completion with uncertainty
> has been used to make grasp planning robust to unseen geometry. We study a
> different interface. Given any reconstructed mesh, which of its faces did
> the cameras actually observe, and does restricting contact to those faces
> change what a robot would do? We answer with a per-face certificate built
> from multi-view evidence and an asset split whose collision mesh is
> verifiably observation-supported. A benchmark compares the certificate with
> training-free alternative confidence signals on geometric accuracy and on
> ground-truth grasp outcome.
