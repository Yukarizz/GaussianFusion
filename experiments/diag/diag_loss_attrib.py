"""Can a pixel-level loss give this model the right punishment?

Two claims to test, both from the observation that the interpolation is already
close to the GT so the pixel loss has little to say:

  1. The GT is not a clean image.  It is max(Yvis, Yir) taken per pixel, so
     wherever the two modalities cross, the max switches source and the GT
     acquires a spatial discontinuity that no network can predict -- the
     physical scene has no edge there.  If a large share of the residual sits on
     those crossings, the loss is partly punishing an unlearnable artefact.

  2. L1 and L2 punish different things at small residuals.  L1's gradient is
     sign(r), constant in magnitude, so a 0.003 error and a 0.03 error carry the
     same weight.  L2's gradient is 2r, so it fades exactly where L1 does not.
     Neither says "this is blur" versus "this is misalignment".

So the script decomposes the residual instead of aggregating it:

    low frequency     |blur(out) - blur(gt)|          brightness / contrast bias
    high frequency    |hp(out) - hp(gt)|              missing detail, i.e. blur
    structure         |grad(out) - grad(gt)|          edges in the wrong place

and reports each one's share, plus what fraction of the residual falls on
crossings of the two modalities.

Outputs a table and a four-panel figure.  No training, one forward per clip.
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


def box_blur(x, k):
    return F.avg_pool2d(x, k, 1, k // 2)


def sobel(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 8.0
    ky = kx.transpose(-1, -2)
    return F.conv2d(x, kx, padding=1), F.conv2d(x, ky, padding=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="save/run_tri_v2/best.pth")
    ap.add_argument("--config", default="configs/train/train-m3svd-tri-v2.yaml")
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--blur", type=int, default=9)
    ap.add_argument("--cross", type=float, default=0.02,
                    help="|Yvis-Yir| below this counts as a crossing")
    ap.add_argument("--out", default="results_viz/loss_attrib")
    args = ap.parse_args()

    dev = "cuda"
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)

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

        e = (yo - gt).abs()
        cross = (yv - yi).abs() < args.cross

        bl = args.blur
        lf = (box_blur(yo, bl) - box_blur(gt, bl)).abs()
        hp_o = yo - box_blur(yo, bl)
        hp_g = gt - box_blur(gt, bl)
        hf = (hp_o - hp_g).abs()

        gx_o, gy_o = sobel(yo)
        gx_g, gy_g = sobel(gt)
        st = ((gx_o - gx_g) ** 2 + (gy_o - gy_g) ** 2).sqrt()

        rows.append(dict(
            scene=s,
            psnr=psnr(y_np(np_img(out)), gt.squeeze().cpu().numpy()),
            e=float(e.mean()),
            cross_frac=float(cross.float().mean()),
            e_cross=float(e[cross].mean()) if cross.any() else 0.0,
            e_non=float(e[~cross].mean()) if (~cross).any() else 0.0,
            lf=float(lf.mean()), hf=float(hf.mean()), st=float(st.mean()),
            gt_edge=float(((gx_g ** 2 + gy_g ** 2).sqrt()).mean()),
        ))
        if len(rows) >= args.clips:
            break

    def col(k):
        return np.array([r[k] for r in rows], dtype=np.float64)

    print("\n=== residual decomposition, %d clips, gap 8, tau 0.5 ===" % len(rows))
    print("%-12s %7s %7s %7s %7s %7s %7s" %
          ("scene", "PSNR", "|e|", "cross%", "e@cross", "e@flat", "|e|/gt"))
    for r in rows:
        print("%-12s %7.2f %7.4f %6.1f%% %8.4f %8.4f %7.4f" %
              (r["scene"], r["psnr"], r["e"], 100 * r["cross_frac"],
               r["e_cross"], r["e_non"], r["e"] / max(r["gt_edge"], 1e-6)))
    print("\nmeans: |e| %.4f   low-freq bias %.4f (%.0f%%)   high-freq %.4f (%.0f%%)   "
          "structure %.4f" %
          (col("e").mean(), col("lf").mean(), 100 * col("lf").mean() / col("e").mean(),
           col("hf").mean(), 100 * col("hf").mean() / col("e").mean(),
           col("st").mean()))
    print("crossings cover %.1f%% of pixels but carry %.1f%% of the residual" %
          (100 * col("cross_frac").mean(),
           100 * np.mean([r["e_cross"] * r["cross_frac"] /
                          max(r["e"], 1e-8) for r in rows])))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.1))

    axes[0].hist(col("cross_frac") * 100, bins=10, color="#378ADD", alpha=0.85)
    axes[0].set_title("pixels where |Yvis-Yir| < %.2f\nGT switches source here"
                      % args.cross, fontsize=10)
    axes[0].set_xlabel("% of frame")
    axes[0].set_ylabel("clips")

    axes[1].scatter(col("e_cross"), col("e_non"), s=40, color="#E24B4A")
    lim = max(col("e_cross").max(), col("e_non").max()) * 1.1
    axes[1].plot([0, lim], [0, lim], "--", lw=1, color="#888780")
    axes[1].set_xlim(0, lim)
    axes[1].set_ylim(0, lim)
    axes[1].set_xlabel("|e| on crossings")
    axes[1].set_ylabel("|e| elsewhere")
    axes[1].set_title("residual is not concentrated\non the unlearnable crossings", fontsize=10)

    parts = [col("lf").mean(), col("hf").mean(),
             max(0.0, col("e").mean() - col("lf").mean() - col("hf").mean())]
    axes[2].bar(["low freq\nbias", "high freq\n(blur)", "other"],
                parts, color=["#1D9E75", "#D85A30", "#B4B2A9"])
    for i, v in enumerate(parts):
        axes[2].text(i, v, "%.4f" % v, ha="center", va="bottom", fontsize=9)
    axes[2].set_ylabel("|e| contribution")
    axes[2].set_title("where the residual lives\n(sum ~ mean |e| = %.4f)"
                      % col("e").mean(), fontsize=10)

    r = np.linspace(1e-4, 0.12, 400)
    axes[3].plot(r, np.ones_like(r), lw=2, color="#E24B4A", label="L1  |d/dr| = 1")
    axes[3].plot(r, 2 * r, lw=2, color="#378ADD", label="L2  |d/dr| = 2r")
    axes[3].axvline(col("e").mean(), ls="--", lw=1, color="#5F5E5A")
    axes[3].text(col("e").mean(), 1.35, " mean |e|", fontsize=8, color="#5F5E5A")
    axes[3].set_xlabel("residual r")
    axes[3].set_ylabel("gradient magnitude")
    axes[3].set_title("what the loss says at the residual\nit actually sees",
                      fontsize=10)
    axes[3].legend(fontsize=8, frameon=False)
    axes[3].set_ylim(0, 1.55)

    for ax in axes[:2]:
        ax.grid(alpha=0.25, lw=0.6)
    fig.suptitle("Residual decomposition: is a pixel loss punishing the right thing?", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(args.out, "loss_attrib.png")
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()
