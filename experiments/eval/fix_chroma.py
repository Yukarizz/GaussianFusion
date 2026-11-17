"""Remove the chroma ghosting / 2x2 colour grid from GaussianFusion renders.

Root cause
----------
The colour head predicts one RGB triple per Gaussian, and the Gaussian grid is
one sample per 2x2 pixel block (PixelUnshuffle).  Chroma therefore lives at half
the spatial resolution and is displaced from the luminance geometry, which shows
up as green/magenta fringes along sharp edges and a 2x2 checkerboard.

Fix
---
Keep the predicted luminance (the part the model is actually trained to fuse)
and take CbCr from the visible branch, exactly as the fusion target of Eq.(1)
and as CDDFuse / EMMA / DCEvo do.  At an unobserved time tau we linearly mix the
two visible anchors' CbCr, so no extra network and no extra frame is needed.

This is a post-render step for the current checkpoint.  The proper model-side
fix is to train conv_color_full, or to drop the colour head entirely and make
the network predict Y only (see FINAL_TODO.md).

    python fix_chroma.py --pred ours.png --vis0 a0.png --vis1 a1.png \
        --tau 0.125 --out ours_clean.png
"""
import argparse

import numpy as np
from PIL import Image


def rgb_to_ycc(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return y, cb, cr


def ycc_to_rgb(y, cb, cr):
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return np.clip(np.stack([r, g, b], -1), 0, 1)


def load(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True, help='rendered RGB from our model')
    ap.add_argument('--vis0', required=True, help='visible frame at anchor 0')
    ap.add_argument('--vis1', required=True, help='visible frame at anchor 1')
    ap.add_argument('--tau', type=float, required=True, help='time of --pred inside [vis0, vis1]')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    y, _, _ = rgb_to_ycc(load(args.pred))
    _, cb0, cr0 = rgb_to_ycc(load(args.vis0))
    _, cb1, cr1 = rgb_to_ycc(load(args.vis1))
    t = float(np.clip(args.tau, 0.0, 1.0))
    cb = (1 - t) * cb0 + t * cb1
    cr = (1 - t) * cr0 + t * cr1

    out = ycc_to_rgb(y, cb, cr)
    Image.fromarray((out * 255).round().astype(np.uint8)).save(args.out)
    print('saved', args.out, '(tau=%.3f, chroma from visible anchors)' % t)


if __name__ == '__main__':
    main()
