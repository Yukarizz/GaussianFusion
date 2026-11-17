"""Does temporal reliability actually separate the two modalities?

Claim under test: at a pixel, the modality that is *temporally consistent*
between the two anchors is the one that should dominate the fusion, and the
visible/infrared disagreement of those consistencies is a signal that only a
video has.  If that is true, a per-pixel weight built from it should beat the
per-pixel brightness max -- which is what the baseline uses and what fails on
night scenes by lifting the whole frame with infrared.

Two things are measured here, in one pass over the same 60 pairs eval_tau.py
uses:

  oracle alpha*   the per-pixel least-squares weight on visible, solved from
                  the GT itself:  alpha* = clip((G - I)(V - I) / (V - I)^2)
                  This is the ceiling of ANY per-pixel two-modality blend.
  our alpha       alpha = sigmoid((u_ir - u_vis) / T), with
                  u = |warp(anchor0) - warp(anchorN)| per modality, i.e. how
                  much the modality disagrees with itself across the gap.
                  T is swept; no fitting against GT is allowed.

Sanity anchor: the maxY(avg) row computed here must equal eval_tau.py's
30.363 dB, otherwise the warps are not the same warps and nothing below means
anything.

Usage  python diag_mtrf.py [--pairs 2] [--out results_viz/mtrf]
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
from scipy import ndimage as ndi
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


def np_img(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * np.log10(1.0 / max(mse, 1e-12))


def lapvar(a):
    lap = (4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1]
           - a[1:-1, :-2] - a[1:-1, 2:])
    return float(lap.var())


def maxy_y(vis, ir):
    return np.maximum(y_np(vis), y_np(ir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/mtrf')
    ap.add_argument('--viz', type=int, default=3, help='how many pairs get a sheet')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    os.makedirs(args.out, exist_ok=True)

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    TEMPS = [0.01, 0.02, 0.04, 0.08, 0.15, 0.30]
    rows, sheets = [], []
    rho_all = []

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
            G = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))

            # --- oracle: least-squares per-pixel weight on visible ---------
            d = V - I
            a_star = np.clip((G - I) * d / (d * d + 1e-6), 0.0, 1.0)
            a_star[d == 0] = 0.5

            # --- our signal: cross-anchor disagreement per modality --------
            uv, ui = np.abs(V0 - V1), np.abs(I0 - I1)
            f = ui - uv

            rho_all.append(spearmanr(a_star.ravel(), f.ravel()).correlation)

            r = dict(scene=s, a0=a0, tau=tau,
                     gt_mean=float(G.mean()),
                     visible=psnr(V, G), ir=psnr(I, G),
                     mean=psnr(0.5 * (V + I), G),
                     maxy=psnr(np.maximum(V, I), G),
                     oracle=psnr(a_star * V + (1 - a_star) * I, G))
            r['lap_maxy'] = lapvar(np.maximum(V, I))
            r['lap_oracle'] = lapvar(a_star * V + (1 - a_star) * I)
            for Tk in TEMPS:
                a = 1.0 / (1.0 + np.exp(-f / Tk))
                r['sig_%g' % Tk] = psnr(a * V + (1 - a) * I, G)
            r['rho'] = rho_all[-1]
            rows.append(r)
            if len(sheets) < args.viz:
                sheets.append((s, a0, G, V, I, a_star, f, mk, tt, f01))

    # ---------------- table ----------------
    keys = ['visible', 'ir', 'mean', 'maxy', 'oracle'] + ['sig_%g' % t for t in TEMPS]
    print('\n=== %d pairs   (sanity: maxy must equal eval_tau.py = 30.363)' % len(rows))
    print('%-10s %8s %8s %8s %8s %6s' % ('row', 'PSNR', 'stack', 'lap', 'd/maxy', 'rho'))
    for k in keys:
        p = float(np.mean([r[k] for r in rows]))
        lp = float(np.mean([r['lap_maxy' if k == 'maxy' else 'lap_oracle']
                            for r in rows])) if k in ('maxy', 'oracle') else float('nan')
        base = float(np.mean([r['maxy'] for r in rows]))
        print('%-10s %8.3f %8s %8s %+8.3f %6s'
              % (k, p, '', ('%.5f' % lp) if lp == lp else '', p - base,
                 ('%+.3f' % np.mean([r['rho'] for r in rows])) if k == 'oracle' else ''))

    with open(os.path.join(args.out, 'mtrf.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('saved', os.path.join(args.out, 'mtrf.csv'))

    # ---------------- summary picture ----------------
    plt.rcParams.update({'text.color': FG, 'axes.labelcolor': FG,
                         'xtick.color': DIM, 'ytick.color': DIM, 'font.size': 9})
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6), facecolor=BG,
                                  gridspec_kw=dict(width_ratios=[1.5, 1]))
    for a in (ax, ax2):
        a.set_facecolor('#1a1d23')
        for sp in a.spines.values():
            sp.set_visible(False)
        a.grid(color='#333844', lw=0.6, alpha=0.9)
        a.set_axisbelow(True)

    pv = [float(np.mean([r[k] for r in rows])) for k in keys]
    cols = ['#6c727d', '#6c727d', '#8a8f98', '#f2b3b5', '#e5484d'] + ['#ff7a45'] * len(TEMPS)
    ypos = np.arange(len(keys))[::-1]
    ax.barh(ypos, pv, 0.62, color=cols, zorder=2)
    for y, v, k in zip(ypos, pv, keys):
        ax.text(v + 0.06, y, '%.2f' % v, va='center', fontsize=7.6,
                color='#ffb08a' if 'sig' in k or k == 'oracle' else '#c9cdd4')
    ax.set_yticks(ypos)
    ax.set_yticklabels([k if 'sig' not in k else 'sigmoid T=%s' % k.split('_')[1]
                        for k in keys], fontsize=8)
    ax.axvline(float(np.mean([r['maxy'] for r in rows])), color='#f2b3b5',
               ls='--', lw=1.0, zorder=1)
    ax.set_xlabel('PSNR (dB), GT = max(Y_vis,Y_ir)', fontsize=8.6)
    ax.set_title('%d pairs  |  dashed = maxY(avg) = the baseline to beat' % len(rows),
                 fontsize=9.6, loc='left')

    ax2.scatter(f.ravel()[::7], a_star.ravel()[::7], s=1.2, alpha=0.25,
                color='#ff7a45')
    ax2.set_xlabel('u_ir - u_vis   (cross-anchor disagreement)', fontsize=8.6)
    ax2.set_ylabel('oracle weight on visible  alpha*', fontsize=8.6)
    ax2.set_title('last pair, rho = %+.3f  (mean over pairs %+.3f)'
                  % (rho_all[-1], float(np.mean(rho_all))), fontsize=9.6, loc='left')
    ax2.set_xlim(-0.25, 0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, '_summary.png'), dpi=150, facecolor=BG)
    plt.close(fig)

    # ---------------- per-pair sheets ----------------
    GAIN = 6.0
    for s, a0, G, V, I, a_star, f, mk, tt, f01 in sheets:
        fig, axs = plt.subplots(2, 4, figsize=(17.0, 8.4), facecolor=BG)
        tiles = [
            (G, 'GT maxY  t=%d' % (a0 + args.gap // 2), None, 0.0),
            (V, 'visible only  PSNR %.2f' % psnr(V, G), None, 0.0),
            (I, 'infrared only  PSNR %.2f' % psnr(I, G), None, 0.0),
            (np.maximum(V, I), 'maxY(avg)  %.2f' % psnr(np.maximum(V, I), G), None, 0.0),
            (a_star, 'oracle alpha*  %.2f' % psnr(a_star * V + (1 - a_star) * I, G),
             'inferno', 0.0),
            (f, 'u_ir - u_vis', 'coolwarm', 0.0),
            (np.abs(np.maximum(V, I) - G), '|maxY - GT| x%g' % GAIN, 'magma', GAIN),
            (np.abs(a_star * V + (1 - a_star) * I - G),
             '|oracle - GT| x%g' % GAIN, 'magma', GAIN),
        ]
        for ax, (img, title, cm, gain) in zip(axs.ravel(), tiles):
            ax.set_facecolor('#1a1d23')
            if cm:
                ax.imshow(np.clip(img * (gain or 1.0), 0, 1), cmap=cm)
            else:
                ax.imshow(np.clip(img * (gain or 1.0), 0, 1), cmap='gray', vmin=0, vmax=1)
            ax.set_title(title, fontsize=8.4, color=FG)
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle('%s  anchor %d  tau=%.2f' % (s, a0, 0.5), color=FG, fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, '%s_%04d.png' % (s, a0)), dpi=140,
                    facecolor=BG)
        plt.close(fig)
    print('viz ->', args.out)


if __name__ == '__main__':
    main()
