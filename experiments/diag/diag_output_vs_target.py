"""Is the fused output a new modality, and is its relation to the GT nonlinear?

The training target is max(Yvis, Yir) on the true middle frame.  The network
emits a fused image, which is neither of the two sensors: it has been through a
render, so its histogram, its contrast and its high-frequency content need not
match either source.  Two questions follow, and they have different fixes:

  1. If the output is systematically smoother than the GT, the loss is being
     minimised by a blurry solution.  That is a capacity/loss-shape problem and
     no distance metric fixes it.  Measured as the ratio of high-pass energy.

  2. If out = f(gt) is not affine, then the two sit in different "modalities"
     and a pixel distance is aligning the wrong things.  Measured by binning the
     GT by intensity and looking at the conditional mean of the output, then
     comparing a global affine fit against a per-bin fit.

The binning matters: a single global affine correction would be free to learn,
so a large nonlinear residual is the interesting case.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_tau import path, arr, tensor, y_np, np_img, maxy_y, psnr, D
from demo_fusion import load_model


def hp_energy(x, k=9):
    b = F.avg_pool2d(x, k, 1, k // 2)
    return (x - b).abs().mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="save/run_tri_v2/best.pth")
    ap.add_argument("--config", default="configs/train/train-m3svd-tri-v2.yaml")
    ap.add_argument("--clips", type=int, default=15)
    ap.add_argument("--bins", type=int, default=20)
    ap.add_argument("--out", default="results_viz/loss_attrib")
    args = ap.parse_args()

    dev = "cuda"
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)

    Y = {"out": [], "gt": [], "vis": [], "ir": []}
    rows = []
    scenes = sorted(os.listdir(os.path.join(D, "visible_Enhance")))
    for s in scenes:
        n = len(glob.glob(os.path.join(D, "visible_Enhance", s, "*.png")))
        if n < 10:
            continue
        a0 = max(1, (n - 8) // 2)
        a1, tm = a0 + 8, a0 + 4
        v0, v1 = tensor(path(s, "vis", a0), dev), tensor(path(s, "vis", a1), dev)
        i0, i1 = tensor(path(s, "ir", a0), dev), tensor(path(s, "ir", a1), dev)
        with torch.inference_mode():
            out = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)

        yv = torch.from_numpy(y_np(arr(path(s, "vis", tm)))).to(dev)[None, None]
        yi = torch.from_numpy(y_np(arr(path(s, "ir", tm)))).to(dev)[None, None]
        gt = torch.maximum(yv, yi)
        yo = torch.from_numpy(y_np(np_img(out))).to(dev)[None, None]

        e_o = float(hp_energy(yo))
        e_g = float(hp_energy(gt))
        rows.append(dict(scene=s, psnr=psnr(y_np(np_img(out)), gt.squeeze().cpu().numpy()),
                         hp_out=e_o, hp_gt=e_g, hp_ratio=e_o / max(e_g, 1e-8),
                         mean_out=float(yo.mean()), mean_gt=float(gt.mean()),
                         std_out=float(yo.std()), std_gt=float(gt.std())))
        for k, v in (("out", yo), ("gt", gt), ("vis", yv), ("ir", yi)):
            Y[k].append(v.flatten().cpu().numpy())
        if len(rows) >= args.clips:
            break

    def col(k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    print("\n=== output vs target, %d clips ===" % len(rows))
    print("%-12s %7s %8s %8s %8s %8s" %
          ("scene", "PSNR", "hp_out", "hp_gt", "ratio", "mean_gt"))
    for r in rows:
        print("%-12s %7.2f %8.4f %8.4f %8.3f %8.4f" %
              (r["scene"], r["psnr"], r["hp_out"], r["hp_gt"], r["hp_ratio"], r["mean_gt"]))
    print("\nmeans: PSNR %.2f   high-pass energy out %.4f vs gt %.4f  -> ratio %.3f" %
          (col("psnr").mean(), col("hp_out").mean(), col("hp_gt").mean(),
           col("hp_ratio").mean()))
    print("        mean %.4f vs %.4f    std %.4f vs %.4f" %
          (col("mean_out").mean(), col("mean_gt").mean(),
           col("std_out").mean(), col("std_gt").mean()))

    allv = {k: np.concatenate(v) for k, v in Y.items()}
    o, g = allv["out"], allv["gt"]

    edges = np.linspace(0, 1, args.bins + 1)
    idx = np.clip(np.digitize(g, edges) - 1, 0, args.bins - 1)
    gx, oy, cnt = [], [], []
    for b in range(args.bins):
        m = idx == b
        if m.sum() < 500:
            continue
        gx.append(g[m].mean())
        oy.append(o[m].mean())
        cnt.append(m.sum())
    gx, oy = np.array(gx), np.array(oy)

    A = np.stack([gx, np.ones_like(gx)], 1)
    coef, *_ = np.linalg.lstsq(A, oy, rcond=None)
    lin = A @ coef
    r2_lin = 1 - ((oy - lin) ** 2).sum() / ((oy - oy.mean()) ** 2).sum()
    dev_bin = oy - gx
    print("\nconditional mean out|gt: global affine fit out = %.4f*gt + %.4f, R2 = %.4f" %
          (coef[0], coef[1], r2_lin))
    print("per-bin deviation from identity: median %+.4f  max %+.4f at gt=%.2f" %
          (np.median(dev_bin), dev_bin[np.argmax(np.abs(dev_bin))],
           gx[np.argmax(np.abs(dev_bin))]))
    print("slope %.4f means the output compresses contrast by %.0f%%" %
          (coef[0], 100 * (1 - coef[0])))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.1))

    axes[0].bar(["out", "gt"], [col("hp_out").mean(), col("hp_gt").mean()],
                color=["#D85A30", "#1D9E75"])
    axes[0].text(0, col("hp_out").mean(), "%.4f" % col("hp_out").mean(),
                 ha="center", va="bottom", fontsize=9)
    axes[0].text(1, col("hp_gt").mean(), "%.4f" % col("hp_gt").mean(),
                 ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("mean |high-pass|")
    axes[0].set_title("detail energy: ratio %.2f\nbelow 1 means the output is smoother"
                      % col("hp_ratio").mean(), fontsize=10)
    axes[0].grid(axis="y", alpha=0.25, lw=0.6)

    axes[1].plot([0, 1], [0, 1], "--", lw=1, color="#888780")
    axes[1].plot(gx, oy, "o-", ms=3, lw=1.6, color="#378ADD")
    axes[1].set_xlabel("GT intensity")
    axes[1].set_ylabel("mean output at that intensity")
    axes[1].set_title("out = f(gt) is nearly identity\nmax deviation %+.3f"
                      % dev_bin[np.argmax(np.abs(dev_bin))], fontsize=10)
    axes[1].grid(alpha=0.25, lw=0.6)

    for k, c in (("gt", "#1D9E75"), ("out", "#D85A30"),
                 ("vis", "#378ADD"), ("ir", "#888780")):
        axes[2].hist(allv[k], bins=80, range=(0, 1), histtype="step",
                     lw=1.2, color=c, label=k, density=True)
    axes[2].set_xlabel("luma")
    axes[2].set_ylabel("density")
    axes[2].set_title("the output does not look like\neither sensor alone", fontsize=10)
    axes[2].legend(fontsize=8, frameon=False)

    axes[3].scatter(gx, dev_bin, s=26, color="#993C1D")
    axes[3].axhline(0, ls="--", lw=1, color="#888780")
    axes[3].set_xlabel("GT intensity")
    axes[3].set_ylabel("mean(out) - gt")
    axes[3].set_title("signed bias by intensity\nis this a modality gap or a filter?"
                      % (), fontsize=10)
    axes[3].grid(alpha=0.25, lw=0.6)

    fig.suptitle("Fused output vs its target: blur, contrast compression, and where the bias sits",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(args.out, "output_vs_target.png")
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()
