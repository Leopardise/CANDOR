# Dataset licenses and non-redistribution notice

This repository does not include, and will never include, raw or derived
content from the following third-party datasets used in the paper's
benchmark:

- ScanNet (Dai et al., 2017) -- requires signing the ScanNet Terms of Use
  and agreeing not to redistribute the data. Request access at
  http://www.scan-net.org/.
- Replica (Straub et al., 2019) -- released by Meta/FAIR under its own
  license; see https://github.com/facebookresearch/Replica-Dataset.
- ETH3D (Schoeps et al., 2017) -- see https://www.eth3d.net/ for the license
  and download terms of the multi-view benchmark.

Concretely, this means the following are intentionally NOT in this repo,
even though our own experiment outputs referenced them:

- Any RGB images, camera poses, or COLMAP sparse/dense models copied from
  or rendered directly out of ScanNet/Replica/ETH3D scans.
- Ground-truth meshes derived from these datasets.

What IS included instead:

- The exact scripts we used to prepare these scenes from an official,
  self-downloaded copy of each dataset (scripts/baselines/00_prepare_*),
  so the benchmark is fully reproducible once you have your own licensed
  copy of the source data.
- Our own numeric outputs measured against that data (Chamfer distance,
  support-angle error, certificate AP/F1, etc.), which are not the datasets
  themselves and do not require redistribution rights.

If you are a dataset maintainer and believe anything in this repository
violates your terms of use, please open an issue and we will address it
immediately.
