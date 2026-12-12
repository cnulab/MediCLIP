"""
[added, not in original code]
Pre-compute anatomy masks (lungs + heart) for CheXpert training images, used by the
optional anatomy-aware anomaly synthesis (config key `anatomy_mask_dir`).

Runs ONCE, offline, in a separate env (`cxrseg`, = mediclip + torchxrayvision==1.2.4) so the
`mediclip` env stays identical to the paper's requirements:

    python tools/make_cxr_masks.py --source data/chexpert        # in the `cxrseg` conda env

Segmenter: torchxrayvision PSPNet trained on ChestX-Det (14 anatomical structures).
Output: <source>/<out_dir>/<same relative path as image>.png, uint8 bit flags:
    bit 0 (value 1) = lung (left or right), bit 1 (value 2) = heart, 0 = neither.
Masks are saved at the original image resolution; the dataset resizes them (nearest).
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
import torchxrayvision as xrv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/chexpert")
    p.add_argument("--split", default="samples/train.json")
    p.add_argument("--out_dir", default="anatomy_masks")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--threshold", type=float, default=0.5)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = xrv.baseline_models.chestx_det.PSPNet().to(device).eval()
    t = model.targets
    lung_idx = [t.index("Left Lung"), t.index("Right Lung")]
    heart_idx = t.index("Heart")

    with open(os.path.join(args.source, args.split)) as f:
        files = [json.loads(line)["filename"] for line in f if line.strip()]

    for i in tqdm(range(0, len(files), args.batch_size)):
        chunk = files[i:i + args.batch_size]
        imgs = [np.array(Image.open(os.path.join(args.source, "images", fn)).convert("L")) for fn in chunk]
        sizes = [im.shape for im in imgs]
        batch = torch.stack([
            F.interpolate(torch.from_numpy(xrv.datasets.normalize(im.astype(np.float32), 255))[None, None],
                          size=(512, 512), mode="bilinear", align_corners=False)[0]
            for im in imgs]).to(device)
        with torch.no_grad():
            prob = torch.sigmoid(model(batch))  # B x 14 x 512 x 512
        for fn, size, pr in zip(chunk, sizes, prob):
            pr = F.interpolate(pr[None], size=size, mode="bilinear", align_corners=False)[0]
            lung = (pr[lung_idx].max(dim=0).values > args.threshold).cpu().numpy()
            heart = (pr[heart_idx] > args.threshold).cpu().numpy()
            out = lung.astype(np.uint8) | (heart.astype(np.uint8) << 1)
            out_path = os.path.join(args.source, args.out_dir, os.path.splitext(fn)[0] + ".png")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            Image.fromarray(out).save(out_path)


if __name__ == "__main__":
    main()
