"""max picks the BRIGHTER modality.  The optimum picks the more ACCURATE one.

Every fusion rule in this project is a statement about which modality to trust
at a pixel, and the ones tested so far -- hard max, every fixed softening, the
learned correction -- all rank the two candidates by LUMA.  But the two warped
anchors are estimates of the same middle frame, and they are not equally good
estimates: one may be brighter simply because infrared sees a heat source the
visible frame cannot, while being the worse estimate of the fused target.

So the honest question is not "which is brighter" but "which is closer", and
that one has a ground truth, which makes it measurable:

    w_bright = 1[Yv > Yi]                    what max does
    w_near   = 1[|Yv - G| > |Yi - G|]        which candidate is closer
    w_star   = the per-pixel convex weight with the smallest error

If w_near beats w_bright by a wide margin, then the failure of every luma-based
rule is not a tuning problem but a RANKING problem, and no amount of softening
the max can fix it -- softening moves along the line between max and mean, and
the correct answer is often on the other side of max, i.e. outside that line.

This also prices the 2.43 dB oracle gap: how much of it is "pick the closer
one" (a discrete decision) and how much is left to a continuous blend.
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
import matplotlib.pyplot as plt  # noqa: E402

GF = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, GF)
from models.gaussian_fusion import flow_warp              # noqa: E402
from demo_fusion import load_model                        # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def y_t(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def psnr(a, b, m=None):
    if m is not None and m.sum() > 64:
        a, b = a[m], b[m]
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--scenes', default='')
    ap.add_argument('--out', default='results_viz/route')
    ap.add_argument('--viz', type=int, default=1)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))
    os.makedirs(args.out, exist_ok=True)

    rows = []
    A = {'bright': [], 'near': [], 'soft': [], 'avg': []}
    Am = {k: [] for k in A}
    disp, gapv = [], []

    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for pi, a0 in enumerate(starts):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            t1 = torch.full((1,), tau, device=dev)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
            with torch.inference_mode():
                f01v, f10v = model.rife(v0, v1, t1)
                f01i, f10i = model.rife(i0, i1, t1)
                Yv = 0.5 * ((flow_warp(y_t(v0), -tt * f01v) +
                             flow_warp(y_t(v1), -((1 - tt) * f10v)))[0, 0].cpu().numpy())
                Yi = 0.5 * ((flow_warp(y_t(i0), -tt * f01i) +
                             flow_warp(y_t(i1), -((1 - tt) * f10i)))[0, 0].cpu().numpy())
                mag = (tt * f01i).norm(dim=1)[0].cpu().numpy()

            g = np.maximum(y_np(arr(path(s, 'vis', tm))), y_np(arr(path(s, 'ir', tm))))
            ev, ei = np.abs(Yv - g), np.abs(Yi - g)

            wb = Yv >= Yi
            wn = ev <= ei
            Yb = np.where(wb, Yv, Yi)
            Yn = np.where(wn, Yv, Yi)
            # per-pixel optimal convex weight on the VISIBLE side, so that
            # w = 1 means "take vis" for every weight in this script
            den = Yv - Yi
            ws = np.where(np.abs(den) > 1e-4, (g - Yi) / np.where(np.abs(den) > 1e-4, den, 1.0),
                          0.5)
            ws = np.clip(ws, 0.0, 1.0)
            Ys = ws * Yv + (1 - ws) * Yi

            thr = float(np.quantile(mag, 0.75))
            mv = mag >= thr
            for k, Y in (('bright', Yb), ('near', Yn), ('soft', Ys),
                         ('avg', 0.5 * (Yv + Yi))):
                A[k].append(psnr(Y, g))
                Am[k].append(psnr(Y, g, mv))
            disp.append(float((wb != wn).mean()))
            gapv.append(float(np.mean(np.abs(Yv - g) - np.abs(Yi - g))))
            rows.append(dict(scene=s, a0=a0, psnr_bright=A['bright'][-1],
                             psnr_near=A['near'][-1], psnr_soft=A['soft'][-1],
                             disagree=disp[-1],
                             gaps=gapv[-1]))

            if pi < args.viz:
                draw(s, a0, args, Yv, Yi, g, Yb, Yn, Ys, wb, wn, ws, ev, ei)

    print('%-8s %9s %9s %9s %9s %8s' %
          ('', 'bright', 'near', 'oracle', 'mean', 'disagree'))
    print('%-8s %9.3f %9.3f %9.3f %9.3f %7.2f%%'
          % ('whole', np.mean(A['bright']), np.mean(A['near']),
             np.mean(A['soft']), np.mean(A['avg']), 100 * np.mean(disp)))
    print('%-8s %9.3f %9.3f %9.3f %9.3f'
          % ('motion', np.mean(Am['bright']), np.mean(Am['near']),
             np.mean(Am['soft']), np.mean(Am['avg'])))
    print()
    print('bright -> near  = %+.3f dB   (the whole cost of ranking by luma)'
          % (np.mean(A['near']) - np.mean(A['bright'])))
    print('near   -> oracle= %+.3f dB   (what a continuous blend still buys)'
          % (np.mean(A['soft']) - np.mean(A['near'])))
    if rows:
        with open(os.path.join(args.out, 'route.csv'), 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print('-> %s/route.csv (%d pairs)' % (args.out, len(rows)))


def draw(s, a0, args, Yv, Yi, g, Yb, Yn, Ys, wb, wn, ws, ev, ei):
    fig, ax = plt.subplots(2, 5, figsize=(18.4, 7.2))
    top = [('warped vis', Yv, 'gray', (0, 1)), ('warped ir', Yi, 'gray', (0, 1)),
           ('pick brighter (max)', Yb, 'gray', (0, 1)),
           ('pick closer', Yn, 'gray', (0, 1)),
           ('oracle blend', Ys, 'gray', (0, 1))]
    for c, (nm, img, cm, rg) in enumerate(top):
        a = ax[0, c]
        a.imshow(img, cmap=cm, vmin=rg[0], vmax=rg[1], interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(nm, fontsize=9)
        if c >= 2:
            a.set_xlabel('PSNR %.2f' % psnr(img, g), fontsize=8)
    bot = [('|vis-GT|', ev, 'inferno', (0, 0.4)), ('|ir-GT|', ei, 'inferno', (0, 0.4)),
           ('w_bright', wb.astype(np.float32), 'gray', (0, 1)),
           ('w_near', wn.astype(np.float32), 'gray', (0, 1)),
           ('oracle w', ws, 'coolwarm', (0, 1))]
    for c, (nm, img, cm, rg) in enumerate(bot):
        a = ax[1, c]
        a.imshow(img, cmap=cm, vmin=rg[0], vmax=rg[1], interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        a.set_title(nm, fontsize=9)
        if nm == 'w_near':
            a.set_xlabel('disagree %.1f%%' % (100 * (wb != wn).mean()), fontsize=8)
    fig.suptitle('%s  a0=%d   ranking by luma vs ranking by accuracy' % (s, a0),
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(args.out, '%s_%04d.png' % (s, a0)), dpi=118)
    plt.close(fig)


if __name__ == '__main__':
    main()
