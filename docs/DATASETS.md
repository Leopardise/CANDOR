# Dataset licensing notice

CANDOR's benchmark is built on three third-party datasets. None of their raw
or derived data (RGB frames, sparse/dense COLMAP models, ground-truth meshes)
is redistributed in this repository -- only the scripts that regenerate the
identical multi-view input we used, and the resulting numeric
metrics/figures.

| Dataset | Used for | Access | License / terms |
|---|---|---|---|
| ScanNet | 30 scenes, main benchmark | [scan-net.org](http://www.scan-net.org/) (registration + data agreement required) | Redistribution of raw/derived scans is prohibited by the ScanNet Terms of Use. |
| Replica | 10 scenes, main benchmark | [github.com/facebookresearch/Replica-Dataset](https://github.com/facebookresearch/Replica-Dataset) | Distributed by Meta/FAIR under its own license; see upstream repo. |
| ETH3D | 15 scenes, real-capture extension (supplementary) | [eth3d.net](https://www.eth3d.net/) | Available for research use; see ETH3D's terms for redistribution limits. |

To reproduce our exact input for a scene:

1. Obtain the official dataset per the links above and agree to its terms.
2. Point `scripts/baselines/00_prepare_datasets.py` (ScanNet/Replica) or
   `scripts/baselines/00b_colmap_eth3d.sh` (ETH3D) at your local copy.
3. Run the corresponding `00_prepare_*` script to regenerate the posed RGB
   views + COLMAP sparse model + GT mesh exactly as used in
   `outputs/baselines_compare/`.

If you only need the *numbers* (not to rerun the pipeline), everything we
report is already in `outputs/baselines_compare/{E0_RESULTS.md,compare/TABLE.md}`
and `experiments/paper/paper.tex` -- no dataset download required.
