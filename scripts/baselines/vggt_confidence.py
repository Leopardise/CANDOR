"""Save VGGT's depth confidence for every image (runs in the VGGT environment, needs a GPU)."""

import argparse
from pathlib import Path

import numpy as np
import torch
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images_square

SIZE = 518  # VGGT's input resolution

p = argparse.ArgumentParser()
p.add_argument("--images", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--model", default="facebook/VGGT-1B")
p.add_argument("--chunk", type=int, default=48, help="images per forward pass; lower it if VRAM runs out")
args = p.parse_args()

paths = sorted(x for x in args.images.iterdir() if x.suffix.lower() in (".png", ".jpg", ".jpeg"))
args.out.mkdir(parents=True, exist_ok=True)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = VGGT.from_pretrained(args.model).eval().cuda()
n_chunks = -(-len(paths) // args.chunk)
for c in range(n_chunks):
    part = paths[c::n_chunks]  # interleaved, so that every pass covers the whole scene
    images, coords = load_and_preprocess_images_square([str(x) for x in part], SIZE)
    images = images.cuda()[None]
    with torch.no_grad():
        with torch.autocast("cuda", dtype=dtype):
            tokens, start = model.aggregator(images)
        with torch.autocast("cuda", enabled=False):
            _, conf = model.depth_head(tokens, images, start)
    conf = conf[0].float().cpu().numpy()  # (S, SIZE, SIZE)
    for path, m, (x1, y1, x2, y2, *_) in zip(part, conf, coords.numpy()):
        crop = m[round(float(y1)) : round(float(y2)), round(float(x1)) : round(float(x2))]  # drop the square padding
        np.save(args.out / f"{path.name}.npy", crop.astype(np.float32))
print(f"wrote {len(paths)} confidence maps")
