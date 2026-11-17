"""Which signal actually predicts the per-pixel fusion weight?

The previous probe (diag_mtrf.py) solved the oracle weight alpha* from the GT
and correlated it with the cross-anchor disagreement u_ir - u_vis, getting
rho ~ 0.  That test was polluted: alpha* is ill-conditioned wherever V and I
are close (the divisor vanishes), and those pixels are the majority, so they
drown the statistic.

This version restricts everything to pixels where the two modalities actually
disagree (|V - I| > 0.05), and asks a sharper question: among the pixels where
the choice matters, does any of these signals sort alpha* monotonically?

  s1  u_ir - u_vis         cross-anchor disagreement, per modality
  s2  |f_vis - f_ir|       how far the two modalities' flow fields disagree
  s3  close - close_ir     |f01 + f10| per modality, the loop-closure residual

If a signal sorts alpha* monotonically, its 5 bins give a monotone map that can
be implemented as a weight with no learned parameters.  If none does, the
per-pixel fusion rule is a dead end for this task and the remaining gap has to
be attacked at the interpolation, not the fusion, stage.

Also reports the oracle ceiling restricted to the same pixels, so the number is
not inflated by ill-conditioned noise.

Usage  python diag_mtrf2.py [--pairs 2]
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.stats import spearmanr

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model                        # noqa: E402
from models.gaussian_fusion import flow_warp              # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()
BG, FG, DIM = '#14161a', '#e6e8eb', '#9aa1ab'


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def y_of(x):
    return (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[0].cpu().numpy()


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def bins(sig, astar, mask, nb=5):
    v, a = sig[mask], astar[mask]
    if v.size < 200:
        return [], []
    qs = np.quantile(v, np.linspace(0, 1, nb + 1))
    mv, ma = [], []
    for i in range(nb):
        lo, hi = qs[i], qs[i + 1]
        m = (v >= lo) & (v <= hi) if i == nb - 1 else (v >= lo) & (v < hi)
        if m.sum() < 20:
            mv.append(np.nan)
            ma.append(np.nan)
            continue
        mv.append(float(np.median(v[m])))
        ma.append(float(a[m].mean()))
    return mv, ma


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/mtrf2')
    ap.add_argument('--disagree', type=float, default=0.05,
                    help='|V - I| above which the pixel is counted')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    rows, store = [], []
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for a0 in starts:
            tm, a1 = a0 + args.gap // 2, a0 + args.gap
            if not os.path.exists(path(s, 'vis', tm)):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
            t1 = torch.full((1,), tau, device=dev)
            with torch.inference_mode():
                f01, f10, mk, im = model.rife(v0, v1, t1, return_mask=True,
                                              return_image=True)
                if01, if10 = model.rife(i0, i1, t1)
                vv0 = flow_warp(v0, -tt * f01)
                vv1 = flow_warp(v1, -((1 - tt) * f10))
                ii0 = flow_warp(i0, -tt * if01)
                ii1 = flow_warp(i1, -((1 - tt) * if10))

            V0, V1 = y_of(vv0), y_of(vv1)
            I0, I1 = y_of(ii0), y_of(ii1)
            V, I = 0.5 * (V0 + V1), 0.5 * (I0 + I1)
            G = np.maximum(y_np(arr(path(s, 'vis', tm))), y_np(arr(path(s, 'ir', tm))))

            d = V - I
            a_star = np.clip((G - I) * d / (d * d + 1e-6), 0.0, 1.0)
            m = np.abs(d) > args.disagree

            s1 = (np.abs(I0 - I1) - np.abs(V0 - V1))
            s2 = (if01 - f01).norm(dim=1)[0].cpu().numpy()
            clos_v = (f01 + f10).norm(dim=1)[0].cpu().numpy()
            clos_i = (if01 + if10).norm(dim=1)[0].cpu().numpy()
            s3 = clos_i - clos_v

            r = dict(scene=s, a0=a0, nonzero_frac=float(m.mean()))
            for nm, sig in (('s1_u', s1), ('s2_flow', s2), ('s3_close', s3)):
                r['rho_' + nm] = float(spearmanr(a_star[m], sig[m]).correlation)
            r['psnr_maxy'] = psnr(np.maximum(V, I), G)
            r['psnr_oracle'] = psnr(a_star * V + (1 - a_star) * I, G)
            # oracle restricted to the disagreeing pixels only
            po = np.maximum(V, I).copy()
            po[m] = (a_star * V + (1 - a_star) * I)[m]
            r['psnr_oracle_m'] = psnr(po, G)
            r['alpha_mean'] = float(a_star[m].mean())
            rows.append(r)
            store.append((s, a0, a_star, s1, s2, s3, m, V, I, G))

    cols = [k for k in rows[0] if k.startswith('rho_')]
    print('\n=== %d pairs, pixels with |V-I| > %.2f (%.1f%% of frame)'
          % (len(rows), args.disagree,
             100 * np.mean([r['nonzero_frac'] for r in rows])))
    print('%-16s %8s' % ('signal', 'Spearman'))
    for k in cols:
        v = np.array([r[k] for r in rows])
        print('%-16s %+8.3f   (|rho|>0.3 in %d/%d pairs)'
              % (k[4:], v.mean(), (np.abs(v) > 0.3).sum(), len(v)))
    print()
    for k in ('psnr_maxy', 'psnr_oracle_m', 'psnr_oracle'):
        print('%-16s %8.3f' % (k, np.mean([r[k] for r in rows])))
    print('%-16s %8.3f' % ('alpha* mean', np.mean([r['alpha_mean'] for r in rows])))

    with open(os.path.join(args.out, 'mtrf2.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- figure: do the bins sort? ----------------
    plt.rcParams.update({'text.color': FG, 'axes.labelcolor': FG,
                         'xtick.color': DIM, 'ytick.color': DIM, 'font.size': 9})
    fig, axs = plt.subplots(1, 4, figsize=(16.4, 4.3), facecolor=BG)
    names = [('s1_u', 'u_ir - u_vis'), ('s2_flow', '|f_vis - f_ir|'),
             ('s3_close', 'closure_ir - closure_vis')]
    for ax, (key, title) in zip(axs[:3], names):
        ax.set_facecolor('#16191f')
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.grid(color='#333844', lw=0.6, alpha=0.9)
        ax.set_axisbelow(True)
        acc = {i: [] for i in range(5)}
        for (s, a0, a_star, s1, s2, s3, m, V, I, G) in store:
            sig = {'s1_u': s1, 's2_flow': s2, 's3_close': s3}[key]
            mv, ma = bins(sig, a_star, m)
            for i, v in enumerate(ma):
                if v == v:
                    acc[i].append(v)
        yy = [np.mean(acc[i]) if acc[i] else np.nan for i in range(5)]
        ax.plot(range(5), yy, 'o-', color='#ff7a45', lw=2.0, ms=7)
        for i, v in enumerate(yy):
            if v == v:
                ax.text(i, v + 0.012, '%.3f' % v, ha='center', fontsize=8,
                        color='#ffb08a')
        ax.set_xticks(range(5))
        ax.set_xticklabels(['q1', 'q2', 'q3', 'q4', 'q5'], fontsize=8)
        ax.set_ylim(0.55, 1.0)
        ax.axhline(0.789, color="#6c727d", ls=":", lw=1.0, zorder=1)
        ax.set_ylabel('mean oracle alpha* per quintile', fontsize=8.4)
        rho = np.mean([r['rho_' + key] for r in rows])
        ax.set_title('%s\nmean Spearman %+.3f' % (title, rho), fontsize=9.2,
                     color=FG, loc='left')

    ax = axs[3]
    ax.set_facecolor('#16191f')
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(color='#333844', lw=0.6, alpha=0.9)
    ax.set_axisbelow(True)
    vals = [np.mean([r['psnr_maxy'] for r in rows]),
            np.mean([r['psnr_oracle_m'] for r in rows]),
            np.mean([r['psnr_oracle'] for r in rows])]
    labs = ['maxY(avg)', 'oracle\n(disagree px only)', 'oracle\n(whole frame)']
    cols = ['#f2b3b5', '#e5484d', '#a8323a']
    ax.bar(range(3), vals, 0.6, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.25, '%.2f' % v, ha='center', fontsize=9, color=FG)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labs, fontsize=8)
    ax.set_ylim(min(vals) - 2.2, max(vals) + 2.0)
    ax.set_ylabel('PSNR (dB)', fontsize=8.4)
    ax.set_title('what a perfect weight is worth\n(%d pairs, GT=maxY)' % len(rows),
                 fontsize=9.2, color=FG, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, '_signals.png'), dpi=150, facecolor=BG)
    print('viz ->', os.path.join(args.out, '_signals.png'))


if __name__ == '__main__':
    main()
