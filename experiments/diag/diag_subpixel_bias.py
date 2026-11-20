"""Is the residual a per-pixel flow, or one constant sub-pixel offset?

RIFE and Farneback disagree by 5x on the magnitude of the correction (0.52 px vs
0.09 px median) yet recover the same PSNR (+0.65 vs +0.64 dB).  If the gain were
driven by the accuracy of the field, that would be impossible.  The alternative
explanation is that the output sits at a constant sub-pixel offset from where it
should be -- a systematic lag of the render or the interpolation -- and any small
shift recovers it.

The test is a brute-force sweep over a single global (dx, dy) applied to the whole
frame.  Two outcomes:

  * a consistent direction across clips, with most of the gain recovered by 2
    numbers  -> a constant offset, and a network is the wrong tool
  * random directions, or much less gain than the per-pixel flow  -> the residual
    really is spatially varying, and supervision is worth building

49 warps per clip, no model forward beyond the one already needed.
"""
import argparse
import glob
import os

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_tau import path, arr, tensor, y_np, np_img, psnr, D
from demo_fusion import load_model


def shift(img, dx, dy):
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="save/run_tri_calib/epoch_1.pth")
    ap.add_argument("--config", default="configs/train/train-m3svd-tri-calib.yaml")
    ap.add_argument("--clips", type=int, default=15)
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--out", default="results_viz/subpixel_bias")
    args = ap.parse_args()

    dev = "cuda"
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)
    grid = np.arange(-3, 4) * args.step

    rows = []
    for s in sorted(os.listdir(os.path.join(D, "visible_Enhance"))):
        n = len(glob.glob(os.path.join(D, "visible_Enhance", s, "*.png")))
        if n < 10:
            continue
        a0 = max(1, (n - 8) // 2)
        a1, tm = a0 + 8, a0 + 4
        v0, v1 = tensor(path(s, "vis", a0), dev), tensor(path(s, "vis", a1), dev)
        i0, i1 = tensor(path(s, "ir", a0), dev), tensor(path(s, "ir", a1), dev)
        with torch.inference_mode():
            out = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)

        yo = np.clip(y_np(np_img(out)), 0, 1).astype(np.float32)
        yv = np.clip(y_np(arr(path(s, "vis", tm))), 0, 1).astype(np.float32)
        yi = np.clip(y_np(arr(path(s, "ir", tm))), 0, 1).astype(np.float32)
        gt = np.maximum(yv, yi)

        base = psnr(yo, gt)
        best = (-1e9, 0.0, 0.0)
        for dx in grid:
            for dy in grid:
                p = psnr(shift(yo, dx, dy), gt)
                if p > best[0]:
                    best = (p, dx, dy)
        rows.append(dict(scene=s, base=base, best=best[0], dx=best[1], dy=best[2],
                         gain=best[0] - base))
        if len(rows) >= args.clips:
            break

    def col(k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    print("\n=== one global sub-pixel shift, %d clips, step %.2f px ===" %
          (len(rows), args.step))
    print("%-12s %7s %7s %7s %7s" % ("scene", "base", "best", "dx", "dy"))
    for r in rows:
        print("%-12s %7.2f %7.2f %+7.2f %+7.2f" %
              (r["scene"], r["base"], r["best"], r["dx"], r["dy"]))
    print("\nmean gain from ONE constant shift: %+.3f dB  (per-pixel flow gave +0.65)" %
          col("gain").mean())
    print("shift direction: dx mean %+.2f (std %.2f), dy mean %+.2f (std %.2f)" %
          (col("dx").mean(), col("dx").std(), col("dy").mean(), col("dy").std()))
    print("clips where |gain| < 0.1 dB: %d/%d" %
          (int((np.abs(col("gain")) < 0.1).sum()), len(rows)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].scatter(col("dx"), col("dy"), s=55, color="#378ADD")
    for r in rows:
        axes[0].annotate(r["scene"][-4:], (r["dx"], r["dy"]), fontsize=6,
                         xytext=(3, 3), textcoords="offset points")
    axes[0].axhline(0, lw=0.8, color="#B4B2A9")
    axes[0].axvline(0, lw=0.8, color="#B4B2A9")
    axes[0].set_xlabel("best dx (px)")
    axes[0].set_ylabel("best dy (px)")
    axes[0].set_title("if these cluster, the residual is a constant\noffset, not a flow field", fontsize=10)
    axes[0].grid(alpha=0.25, lw=0.6)

    axes[1].bar(np.arange(len(rows)), col("gain"), color="#1D9E75")
    axes[1].axhline(0.651, ls="--", lw=1.2, color="#E24B4A")
    axes[1].text(0.2, 0.66, "per-pixel flow +0.651", fontsize=8, color="#E24B4A")
    axes[1].set_xticks(range(len(rows)))
    axes[1].set_xticklabels([r["scene"] for r in rows], rotation=60, ha="right", fontsize=7)
    axes[1].set_ylabel("PSNR gain (dB)")
    axes[1].set_title("how much of the flow's gain\nsurvives as a single shift", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25, lw=0.6)

    fig.suptitle("Constant offset or spatially varying flow", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p = os.path.join(args.out, "subpixel_bias.png")
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()
