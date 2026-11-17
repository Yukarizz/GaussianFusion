"""Is the per-pixel max itself the problem?

The oracle weight from diag_mtrf2.py averages 0.79 on visible, not 1.0.  Under
a GT defined as max(Y_vis, Y_ir) that is backwards: if the two warps were
exact, the max would be exact by construction.  The reason it is not is that
V and I here are *interpolated* -- each carries its own error, and the max of
two noisy estimates is biased upward wherever both overshoot.  Hard max is an
error amplifier, and the GT's own max is computed on clean frames, so the two
maxes are not the same object.

If that is the mechanism, softening the max should recover most of the 2.4 dB
that the oracle is worth, with no learned parameters and no GT access at
runtime.  Tested here, on the same 60 pairs:

  hard     max(V, I)                            the current baseline rule
  pnorm    ((V^p + I^p) / 2)^(1/p)              p -> inf is max, p=1 is mean
  sig      w*V + (1-w)*I, w = sigmoid((V-I)/tau) soft switch, near-equal
                                                  pixels blend instead of fight
  fixed    a*V + (1-a)*I, a = 0.79               what the oracle mean suggests
  oracle   per-pixel alpha solved from the GT    ceiling

Every row is per-clip comparable, so the per-clip table shows which scenes pay
for the gain and which ones lose the infrared highlight they legitimately need.

Usage  python diag_softmax.py [--pairs 2]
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


def lapvar(a):
    lap = (4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1]
           - a[1:-1, :-2] - a[1:-1, 2:])
    return float(lap.var())


PS = [2, 3, 5, 8, 16]
TAUS = [0.02, 0.05, 0.10, 0.20]


def build(V, I):
    out = {'hard': np.maximum(V, I)}
    for p in PS:
        out['pnorm%d' % p] = ((V ** p + I ** p) / 2.0) ** (1.0 / p)
    for t in TAUS:
        w = 1.0 / (1.0 + np.exp(-(V - I) / t))
        out['sig%g' % t] = w * V + (1 - w) * I
    out['fixed0.79'] = 0.79 * V + 0.21 * I
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/softmax')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    rows, keep = [], {}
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

            V = 0.5 * (y_of(vv0) + y_of(vv1))
            I = 0.5 * (y_of(ii0) + y_of(ii1))
            G = np.maximum(y_np(arr(path(s, 'vis', tm))), y_np(arr(path(s, 'ir', tm))))

            cand = build(V, I)
            d = V - I
            a_star = np.clip((G - I) * d / (d * d + 1e-6), 0.0, 1.0)
            cand['oracle'] = a_star * V + (1 - a_star) * I

            r = dict(scene=s, a0=a0)
            for k, v in cand.items():
                r['psnr_' + k] = psnr(v, G)
                r['lap_' + k] = lapvar(v)
            rows.append(r)
            # keep two clips for the picture: the worst night case and a
            # pedestrian case where infrared legitimately saves the frame
            if s in ('0117_1620', '0111_1716') and s not in keep:
                keep[s] = (s, a0, G, V, I, cand)

    keys = ['hard', 'pnorm2', 'pnorm3', 'pnorm5', 'pnorm8', 'pnorm16',
            'sig0.02', 'sig0.05', 'sig0.1', 'sig0.2', 'fixed0.79', 'oracle']
    base = np.mean([r['psnr_hard'] for r in rows])
    print('\n=== %d pairs   hard max = %.3f dB' % (len(rows), base))
    print('%-12s %8s %8s %8s %6s' % ('rule', 'PSNR', 'delta', 'lap', 'wins'))
    for k in keys:
        p = np.mean([r['psnr_' + k] for r in rows])
        lp = np.mean([r['lap_' + k] for r in rows])
        w = sum(1 for r in rows if r['psnr_' + k] > r['psnr_hard'] + 1e-9)
        print('%-12s %8.3f %+8.3f %8.5f %5d/%d' % (k, p, p - base, lp, w, len(rows)))

    with open(os.path.join(args.out, 'softmax.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------- summary ----------------
    plt.rcParams.update({'text.color': FG, 'axes.labelcolor': FG,
                         'xtick.color': DIM, 'ytick.color': DIM, 'font.size': 9})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.4), facecolor=BG,
                                  gridspec_kw=dict(width_ratios=[1.15, 1]))
    for a in (ax, ax2):
        a.set_facecolor('#16191f')
        for sp in a.spines.values():
            sp.set_visible(False)
        a.grid(color='#333844', lw=0.6, alpha=0.9)
        a.set_axisbelow(True)

    vals = [np.mean([r['psnr_' + k] for r in rows]) for k in keys]
    order = np.argsort(vals)[::-1]
    ypos = np.arange(len(keys))[::-1]
    cmap = plt.get_cmap('OrRd')
    norm = (np.array(vals) - min(vals)) / max(max(vals) - min(vals), 1e-9)
    for y, i in zip(ypos, order):
        ax.barh(y, vals[i], 0.62, color=cmap(0.25 + 0.6 * norm[i]), zorder=2)
        ax.text(vals[i] + 0.05, y, '%.2f  (%+.2f)' % (vals[i], vals[i] - base),
                va='center', fontsize=8, color=FG)
    ax.set_yticks(ypos)
    ax.set_yticklabels([keys[i] for i in order], fontsize=8.6)
    ax.axvline(base, color='#f2b3b5', ls='--', lw=1.1)
    ax.set_xlim(min(vals) - 1.2, max(vals) + 1.6)
    ax.set_xlabel('PSNR (dB), GT = max(Y_vis, Y_ir)', fontsize=8.6)
    ax.set_title('fusion rule only, same warps, %d pairs  |  dashed = hard max'
                 % len(rows), fontsize=9.8, loc='left')

    # per-clip delta of the best soft rule vs hard max
    best = keys[int(np.argmax([np.mean([r['psnr_' + k] for r in rows])
                               for k in keys if k != 'oracle']))]
    dl = np.array([r['psnr_' + best] - r['psnr_hard'] for r in rows])
    sc = [r['scene'] for r in rows]
    o = np.argsort(dl)
    ax2.barh(np.arange(len(dl)), dl[o], 0.7,
             color=['#e5484d' if v >= 0 else '#2f9e63' for v in dl[o]], zorder=2)
    for y, v in zip(np.arange(len(dl)), dl[o]):
        if abs(v) > 0.4:
            ax2.text(v + (0.06 if v >= 0 else -0.06), y, '%+.1f' % v,
                     va='center', ha='left' if v >= 0 else 'right',
                     fontsize=6.2, color='#d9dde3')
    ax2.axvline(0, color='#6c727d', lw=1.0)
    ax2.set_yticks([])
    ax2.set_xlabel('PSNR(%s) - PSNR(hard), per pair' % best, fontsize=8.4)
    ax2.set_title('where the soft rule helps and where it costs\n'
                  '(%d improve, %d regress)' % ((dl > 0).sum(), (dl <= 0).sum()),
                  fontsize=9.4, loc='left')
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, '_rules.png'), dpi=150, facecolor=BG)
    plt.close(fig)

    # ---------------- two scenes, side by side ----------------
    GAIN = 6.0
    for s, (_, a0, G, V, I, cand) in keep.items():
        tiles = [('GT maxY  t=%d' % (a0 + args.gap // 2), G),
                 ('hard max  %.2f' % psnr(cand['hard'], G), cand['hard']),
                 ('%s  %.2f' % (best, psnr(cand[best], G)), cand[best])]
        fig, axs = plt.subplots(2, 4, figsize=(17.4, 8.6), facecolor=BG)
        for ax, (t, img) in zip(axs[0, :3], tiles):
            ax.set_facecolor('#16191f')
            ax.imshow(np.clip(img, 0, 1), cmap='gray', vmin=0, vmax=1)
            ax.set_title(t, fontsize=9, color=FG)
            ax.set_xticks([])
            ax.set_yticks([])
        axs[0, 3].set_facecolor('#16191f')
        axs[0, 3].imshow(np.clip((V - I) * 3, -1, 1), cmap='coolwarm')
        axs[0, 3].set_title('V - I  x3', fontsize=9, color=FG)
        axs[0, 3].set_xticks([])
        axs[0, 3].set_yticks([])
        errs = [('|hard - GT| x%g' % GAIN, np.abs(cand['hard'] - G)),
                ('|%s - GT| x%g' % (best, GAIN), np.abs(cand[best] - G)),
                ('|max - GT|, red where hard is worse', None)]
        for ax, (t, e) in zip(axs[1, :2], errs[:2]):
            ax.set_facecolor('#16191f')
            ax.imshow(np.clip(e * GAIN, 0, 1), cmap='magma')
            ax.set_title(t, fontsize=9, color=FG)
            ax.set_xticks([])
            ax.set_yticks([])
        ax = axs[1, 2]
        ax.set_facecolor('#16191f')
        both = np.stack([np.clip(np.abs(cand['hard'] - G) * GAIN, 0, 1),
                         np.clip(np.abs(cand[best] - G) * GAIN, 0, 1),
                         np.zeros_like(G)], -1)
        ax.imshow(np.clip(both, 0, 1))
        ax.set_title('R = hard error, G = %s error' % best, fontsize=9, color=FG)
        ax.set_xticks([])
        ax.set_yticks([])
        ax = axs[1, 3]
        ax.set_facecolor('#16191f')
        ax.axis('off')
        ax.text(0.02, 0.95, '%s  anchor %d' % (s, a0), color=FG, fontsize=11,
                va='top', transform=ax.transAxes)
        lines = ['hard %.2f dB' % psnr(cand['hard'], G)]
        for k in ['pnorm3', 'pnorm5', 'sig0.05', 'sig0.1', 'fixed0.79', 'oracle']:
            lines.append('%-10s %.2f' % (k, psnr(cand[k], G)))
        ax.text(0.02, 0.86, '\n'.join(lines), color=DIM, fontsize=9.4, va='top',
                transform=ax.transAxes, family='monospace')
        fig.suptitle('fusion rule comparison on one pair', color=FG, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, '%s_%04d.png' % (s, a0)), dpi=140,
                    facecolor=BG)
        plt.close(fig)
    print('viz ->', args.out)
    print('best non-oracle rule:', best)


if __name__ == '__main__':
    main()
