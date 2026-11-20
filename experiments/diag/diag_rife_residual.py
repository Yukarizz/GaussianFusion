"""What is the ceiling if a sub-network could predict the out -> GT flow exactly?

The proposal is to supervise a new head with the flow RIFE estimates between the
model output and the ground truth, then warp the output by the predicted flow at
inference time (when no GT exists).  Before building that head, measure the
ceiling: warp the output by the estimated flow and see how much PSNR is
recoverable.  A head cannot beat its own supervision target.

RIFE is built to interpolate, so t=1.0 may be out of its design range; t=0.5 is
also measured and the displacement scaled by 2, which is what its linear-flow
assumption implies.  Whichever recovers more is the one worth imitating.

Farneback is included as a second opinion, because a single estimator being
wrong is exactly the failure mode that produced the 5.78 px target we chased for
a week.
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
from models.gaussian_fusion import flow_warp


def to3(y):
    return torch.from_numpy(y)[None, None].repeat(1, 3, 1, 1)


def farneback(a, b):
    u8 = lambda x: np.clip(x * 255, 0, 255).astype(np.uint8)
    f = cv2.calcOpticalFlowFarneback(u8(a), u8(b), None, 0.5, 4, 21, 4, 7, 1.5, 0)
    return torch.from_numpy(f.transpose(2, 0, 1))[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="save/run_tri_calib/epoch_1.pth")
    ap.add_argument("--config", default="configs/train/train-m3svd-tri-calib.yaml")
    ap.add_argument("--clips", type=int, default=15)
    ap.add_argument("--out", default="results_viz/rife_residual")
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
        y3, g3 = to3(yo).to(dev), to3(gt).to(dev)

        rec = dict(scene=s, base=psnr(yo, gt))
        with torch.inference_mode():
            for tag, tt in (("t1", 1.0), ("t05", 0.5)):
                f01, f10 = model.rife(y3, g3, torch.full((1,), tt, device=dev))
                scale = 1.0  # flow_01 is the full 0->1 displacement
                res = f01 * scale
                wp = flow_warp(y3, -res)
                rec["rife_" + tag] = psnr(y_np(np_img(wp)), gt)
                rec["d_" + tag] = float(res.norm(dim=1).median())
                rec["d95_" + tag] = float(res.norm(dim=1).quantile(0.95))
        fb = farneback(yo, gt).to(dev)
        rec["fb"] = psnr(y_np(np_img(flow_warp(y3, -fb))), gt)
        rec["d_fb"] = float(fb.norm(dim=1).median())

        rows.append(rec)
        if len(rows) >= args.clips:
            break

    def col(k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    print("\n=== ceiling of an out->GT flow, %d clips ===" % len(rows))
    print("%-12s %7s %8s %8s %8s %8s" %
          ("scene", "base", "rife t1", "rife t.5", "farneback", "|d| t1"))
    for r in rows:
        print("%-12s %7.2f %+8.2f %+8.2f %+8.2f %8.2f" %
              (r["scene"], r["base"], r["rife_t1"] - r["base"],
               r["rife_t05"] - r["base"], r["fb"] - r["base"], r["d_t1"]))
    print("\nmean gain: rife t1 %+.3f  rife t0.5 %+.3f  farneback %+.3f dB" %
          ((col("rife_t1") - col("base")).mean(),
           (col("rife_t05") - col("base")).mean(),
           (col("fb") - col("base")).mean()))
    print("mean |d|: t1 %.2f px  farneback %.2f px" % (col("d_t1").mean(), col("d_fb").mean()))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    idx = np.arange(len(rows))
    for k, (tag, c) in enumerate((("rife_t1", "#1D9E75"), ("rife_t05", "#378ADD"),
                                  ("fb", "#D85A30"))):
        axes[0].bar(idx + (k - 1) * 0.26, col(tag) - col("base"), 0.25, color=c,
                    label={"rife_t1": "RIFE t=1", "rife_t05": "RIFE t=.5",
                           "fb": "Farneback"}[tag])
    axes[0].axhline(0, lw=1, color="#5F5E5A")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels([r["scene"] for r in rows], rotation=60, ha="right", fontsize=7)
    axes[0].set_ylabel("PSNR gain from warping (dB)")
    axes[0].set_title("the ceiling a supervised head can reach", fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis="y", alpha=0.25, lw=0.6)

    axes[1].hist(col("d_t1"), bins=12, color="#1D9E75", alpha=0.85)
    axes[1].set_xlabel("median |flow| (px)")
    axes[1].set_ylabel("clips")
    axes[1].set_title("the correction the head must predict\nis sub-pixel", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25, lw=0.6)

    fig.suptitle("Can RIFE measure the residual between the output and its target?", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    p = os.path.join(args.out, "rife_residual.png")
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()
