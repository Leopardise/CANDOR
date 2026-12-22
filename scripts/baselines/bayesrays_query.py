"""Read Bayes' Rays log10 uncertainty at given points (runs in the BayesRays environment, needs a GPU).

Same formula as ``get_uncertainty`` in bayesrays/scripts/output_uncertainty.py.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from bayesrays.utils.utils import find_grid_indices
from nerfstudio.utils.eval_utils import eval_setup

N_RAYS = 4096 * 1000  # rays used to accumulate the Hessian (ns-uncertainty defaults)

p = argparse.ArgumentParser()
p.add_argument("--config", type=Path, required=True)
p.add_argument("--hessian", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
args = p.parse_args()

model = eval_setup(args.config)[1].model
hessian = torch.tensor(np.load(args.hessian)).cuda()
lod = round(np.log2(round(len(hessian) ** (1 / 3)) - 1))
variance = 1.0 / (hessian / N_RAYS + 1e-4 / (2**lod) ** 3)
aabb = model.scene_box.aabb.cuda()
for query in sorted(args.out.glob("query_*.npy")):
    values = []
    with torch.no_grad():
        for pts in torch.tensor(np.load(query)).split(1_000_000):
            idx, w = find_grid_indices(
                pts.cuda()[None], aabb, model.field.spatial_distortion, lod, "cuda", zero_out=False
            )
            w2 = w**2 / (w**2).sum(0, keepdim=True)
            values.append(torch.log10((variance[idx.long()] * w2).sum(0).sqrt() + 1e-12).cpu().numpy())
    np.save(args.out / query.name.replace("query_", "log_unc_"), np.concatenate(values).astype(np.float32))
