"""
[added, not in original code]
Pre-compute head masks for BrainMRI training images, used by the optional anatomy-aware
anomaly synthesis (config key `anatomy_mask_dir`, same mechanism as the CheXpert masks of C1).

No pretrained model is needed: the background of these MRI slices is nearly black, so the head is
found by thresholding (Otsu), keeping the largest connected component and filling its holes.
The mask is then eroded a little to drop the scalp/skull rim, since tumours lie inside the brain.

    python tools/make_brain_masks.py --source data/brainmri        # in the `mediclip` conda env

Output: <source>/<out_dir>/<same relative path as image>.png, uint8, 1 = head (brain), 0 = background.
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage


def head_mask(gray, erode_frac):
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = blur > min(otsu, 40) * 0.5          # dark background vs any tissue
    b = max(1, int(0.02 * min(gray.shape)))   # ignore a thin strip at the edge (frames, text bars)
    fg[:b], fg[-b:], fg[:, :b], fg[:, -b:] = 0, 0, 0, 0
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    fg = ndimage.binary_fill_holes(fg).astype(np.uint8)   # solid head (fills CSF / dark gaps)
    # opening cuts thin bridges to text bars / scanner annotations at the image edge
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return np.zeros_like(gray, dtype=np.uint8)
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    m = ndimage.binary_fill_holes(lab == largest)
    r = int(round(erode_frac * min(gray.shape)))
    if r > 0:
        m = cv2.erode(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    return m.astype(np.uint8)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/brainmri")
    p.add_argument("--split", default="samples/train.json")
    p.add_argument("--out_dir", default="anatomy_masks")
    p.add_argument("--erode_frac", type=float, default=0.03, help="erosion radius as a fraction of image size")
    args = p.parse_args()

    with open(os.path.join(args.source, args.split)) as f:
        files = [json.loads(line)["filename"] for line in f if line.strip()]
    covers = []
    for fn in files:
        gray = np.array(Image.open(os.path.join(args.source, "images", fn)).convert("L"))
        m = head_mask(gray, args.erode_frac)
        covers.append(m.mean())
        out_path = os.path.join(args.source, args.out_dir, os.path.splitext(fn)[0] + ".png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        Image.fromarray(m).save(out_path)
    print(f"{len(files)} masks written to {os.path.join(args.source, args.out_dir)}; "
          f"head covers {100 * np.mean(covers):.0f}% of the image on average "
          f"(min {100 * np.min(covers):.0f}%, max {100 * np.max(covers):.0f}%)")


if __name__ == "__main__":
    main()
