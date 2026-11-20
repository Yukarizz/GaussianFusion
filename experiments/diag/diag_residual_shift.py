"""Is the remaining residual a displacement, or just different texture?

If the output were misaligned, then estimating a dense flow from output to GT and
warping by it would recover a large part of the PSNR.  If the output were merely
textured differently -- softer edges, different micro-structure -- no warp would
help, and the residual would be irreducible by any geometric fix.

That distinction decides where to spend effort: displacement points at the flow
and the calibration module, texture points at the loss or the renderer.  The two
have nothing in common beyond the number they produce.

Farneback is used only as a measuring instrument here, never in the model; it is
accurate enough to separate 0.2 px from 1 px.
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


def u8(x):
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def warp_by(img, flow):
    h, w = img.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx - flow[..., 0], gy - flow[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="save/run_tri_v2/best.pth")
    ap.add_argument("--config", default="configs/train/train-m3svd-tri-v2.yaml")
    ap.add_argument("--clips", type=int, default=15)
    ap.add_argument("--out", default="results_viz/loss_attrib")
    args = ap.parse_args()

    dev = "cuda"
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)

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

        flow = cv2.calcOpticalFlowFarneback(
            u8(yo), u8(gt), None, 0.5, 4, 21, 4, 7, 1.5, 0)
        wp = warp_by(yo, flow)
        mag = np.hypot(flow[..., 0], flow[..., 1])

        rows.append(dict(
            scene=s,
            psnr_before=psnr(yo, gt),
            psnr_after=psnr(np.clip(wp, 0, 1), gt),
            d_med=float(np.median(mag)), d_p90=float(np.quantile(mag, 0.9)),
            d_max=float(mag.max()),
        ))
        if len(rows) >= args.clips:
            break

    def col(k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    gain = col("psnr_after") - col("psnr_before")
    print("\n=== would a warp fix it?  %d clips ===" % len(rows))
    print("%-12s %7s %7s %7s %7s %7s" %
          ("scene", "before", "after", "gain", "d_med", "d_p90"))
    for r, g in zip(rows, gain):
        print("%-12s %7.2f %7.2f %+7.2f %7.2f %7.2f" %
              (r["scene"], r["psnr_before"], r["psnr_after"], g, r["d_med"], r["d_p90"]))
    print("\nmeans: %.2f -> %.2f  gain %+.3f dB   |d| median %.2f px, p90 %.2f px" %
          (col("psnr_before").mean(), col("psnr_after").mean(), gain.mean(),
           col("d_med").mean(), col("d_p90").mean()))
    print("clips where a warp helps by >0.3 dB: %d/%d" %
          (int((gain > 0.3).sum()), len(gain)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    axes[0].bar(np.arange(len(rows)) - 0.2, col("psnr_before"), 0.4,
                color="#D85A30", label="output as is")
    axes[0].bar(np.arange(len(rows)) + 0.2, col("psnr_after"), 0.4,
                color="#1D9E75", label="best warp applied")
    axes[0].set_xticks(range(len(rows)))
    axes[0].set_xticklabels([r["scene"] for r in rows], rotation=60, ha="right", fontsize=7)
    axes[0].set_ylabel("PSNR (dB)")
    axes[0].set_title("as is vs best warp\nmean gain %+.2f dB" % gain.mean(), fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis="y", alpha=0.25, lw=0.6)

    axes[1].hist(gain, bins=10, color="#378ADD", alpha=0.85)
    axes[1].axvline(0, ls="--", lw=1, color="#5F5E5A")
    axes[1].axvline(gain.mean(), ls="-", lw=1.5, color="#E24B4A")
    axes[1].text(gain.mean(), axes[1].get_ylim()[1] * 0.9,
                 " mean %+.2f dB" % gain.mean(), color="#E24B4A", fontsize=9)
    axes[1].set_xlabel("PSNR gain from warping")
    axes[1].set_ylabel("clips")
    axes[1].set_title("%d clips gain nothing, %d gain over 1 dB\nso this is not one regime"
                      % (int((np.abs(gain) < 0.15).sum()), int((gain > 1.0).sum())),
                      fontsize=10)
    axes[1].grid(axis="y", alpha=0.25, lw=0.6)

    fig.suptitle("How much of the residual is a displacement the output could still be moved out of", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p = os.path.join(args.out, "residual_shift.png")
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()
