"""The same clip through the floor, the old model, and the refined model.

Every panel carries its own numbers, because a table elsewhere is not a
substitute: the claim is sub-pixel, and sub-pixel is only credible next to the
error map that shows where it went.

Row pair per clip:
    images        GT / maxY(avg) floor / v2 / refined / |d| of the refiner
    error x gain  |pred - GT| for the three predictions, plus where the
                  refiner improved over v2 (blue) and hurt it (red)

The two clips are the largest and the smallest per-pair gain of the refiner
over v2, so the figure cannot quietly show only the good case.
"""
import argparse
import glob
import os

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from eval_tau import (path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr,
                      main_regions, D)
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def run(model, v0, i0, v1, i1, tau=0.5):
    """One forward, plus the images and the refiner flow it used."""
    t1 = torch.full((1,), tau, device='cuda')
    tt = torch.full((1, 1, 1, 1), tau, device='cuda', dtype=v0.dtype)
    with torch.inference_mode():
        model.arm_flow_selfsup()
        pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                          model._flow_cache[2])
        w0 = flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype)))
        wn = flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype)))
        if01, if10 = model.rife(i0, i1, t1)
        ia0 = np_img(flow_warp(i0, -tt * if01))
        ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
        d = model._res_pred[0].norm(dim=0).cpu().numpy() if \
            getattr(model, '_res_pred', None) is not None else None
    out = dict(floor=maxy(0.5 * (np_img(w0) + np_img(wn)), 0.5 * (ia0 + ia1)),
               model=np_img(pred), d=d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v2', default='save/run_tri_v2/best.pth')
    ap.add_argument('--v2cfg', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--ref', default='save/run_tri_refine/best.pth')
    ap.add_argument('--refcfg', default='configs/train/train-m3svd-tri-refine.yaml')
    ap.add_argument('--pairs', type=int, default=3)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--gain', type=float, default=5.0)
    ap.add_argument('--clip', default='',
                    help='scene, or scene:a0 -- show that pair instead of the '
                         'largest and smallest gain')
    ap.add_argument('--out', default='results_viz/refine/fig_refine.png')
    args = ap.parse_args()

    m2 = load_model(args.v2, args.v2cfg, 'cuda').eval()
    mr = load_model(args.ref, args.refcfg, 'cuda').eval()

    recs = []
    for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = sorted(set(min(1 + int(round(k * room / max(args.pairs, 1))),
                                n - args.gap - 1) for k in range(args.pairs)))
        for a0 in starts:
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), 'cuda'), tensor(path(s, 'vis', a1), 'cuda')
            i0, i1 = tensor(path(s, 'ir', a0), 'cuda'), tensor(path(s, 'ir', a1), 'cuda')
            o2 = run(m2, v0, i0, v1, i1, tau)
            orf = run(mr, v0, i0, v1, i1, tau)
            g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
            with torch.inference_mode():
                f01, _ = m2.rife(v0, v1, torch.full((1,), tau, device='cuda'))
            mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
            msk = mag >= float(np.quantile(mag, 0.75))
            p2, pr = psnr(y_np(o2['model']), g), psnr(y_np(orf['model']), g)
            recs.append(dict(s=s, a0=a0, tm=tm, g=g, msk=msk, gain=pr - p2,
                             v2=o2, ref=orf,
                             p2=p2, pr=pr,
                             p2m=psnr(y_np(o2['model'])[msk], g[msk]),
                             prm=psnr(y_np(orf['model'])[msk], g[msk]),
                             pf=psnr(y_np(o2['floor']), g),
                             pfm=psnr(y_np(o2['floor'])[msk], g[msk])))

    recs.sort(key=lambda r: r['gain'])
    if args.clip:
        want = args.clip.split(':')
        picks = [r for r in recs if r['s'] == want[0] and
                 (len(want) == 1 or str(r['a0']) == want[1])]
        assert picks, 'no pair for %s' % args.clip
        picks = picks[:2]
    else:
        picks = [recs[-1], recs[0]]
    print('gain over %d pairs: mean %+.3f  median %+.3f  win %d/%d  best %+.3f %s  worst %+.3f %s'
          % (len(recs), np.mean([r['gain'] for r in recs]),
             np.median([r['gain'] for r in recs]),
             int(sum(r['gain'] > 0 for r in recs)), len(recs),
             recs[-1]['gain'], recs[-1]['s'], recs[0]['gain'], recs[0]['s']))

    ncol = 5
    nrow = 2 * len(picks)
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(3.05 * ncol, 2.5 * nrow + 2.2))
    if nrow == 2:
        axes = axes.reshape(2, ncol)
    for r, rec in enumerate(picks):
        ri, re_ = 2 * r, 2 * r + 1
        panels = [('GT  max(Yvis,Yir)', rec['g'], None),
                  ('maxY(avg) floor\nPSNR %.2f  mot %.2f' % (rec['pf'], rec['pfm']),
                   y_np(rec['v2']['floor']), rec['pf']),
                  ('v2 (baseline+focus)\nPSNR %.2f  mot %.2f' % (rec['p2'], rec['p2m']),
                   y_np(rec['v2']['model']), rec['p2']),
                  ('+ sub-pixel refiner\nPSNR %.2f  mot %.2f'
                   % (rec['pr'], rec['prm']), y_np(rec['ref']['model']), rec['pr'])]
        for j, (name, img, _) in enumerate(panels):
            ax = axes[ri, j]
            ax.imshow(np.repeat(np.clip(img, 0, 1)[..., None], 3, 2),
                      interpolation='nearest', vmin=0, vmax=1)
            if j > 0:
                ax.contour(main_regions(rec['msk']).astype(np.float32),
                           levels=[0.5], colors='#00e07a', linewidths=0.7, alpha=0.7)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(name, fontsize=8.2)
            if j == 0:
                ax.set_ylabel('%s  a0=%d' % (rec['s'], rec['a0']), fontsize=8.5)
        # the flow the refiner applied
        ax = axes[ri, 4]
        d = rec['ref']['d']
        if d is None:
            ax.text(0.5, 0.5, 'no field', ha='center', fontsize=8)
            ax.axis('off')
        else:
            im = ax.imshow(d, cmap='magma', vmin=0, vmax=0.3,
                           interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title('|refiner flow| px  (colour to 0.3)\nmedian %.3f  p95 %.3f'
                         % (np.median(d), np.quantile(d, 0.95)), fontsize=8.2)
            cb = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
            cb.ax.tick_params(labelsize=6.5)
        # error maps
        for j, (name, img) in enumerate([('maxY(avg) floor', rec['v2']['floor']),
                                         ('v2', rec['v2']['model']),
                                         ('+ refiner', rec['ref']['model'])]):
            ax = axes[re_, j]
            e = np.abs(y_np(img) - rec['g']) * args.gain
            ax.imshow(np.clip(e, 0, 0.4), cmap='inferno', vmin=0, vmax=0.4,
                      interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title('|err| x%g  mean %.4f' % (args.gain, e.mean() / args.gain),
                         fontsize=7.8)
        # where the refiner helped
        ax = axes[re_, 3]
        e2 = np.abs(y_np(rec['v2']['model']) - rec['g'])
        er = np.abs(y_np(rec['ref']['model']) - rec['g'])
        delta = (e2 - er) * args.gain
        ax.imshow(np.clip(delta, -0.1, 0.1), cmap='coolwarm', vmin=-0.1, vmax=0.1,
                  interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title('error removed  (blue = better)\nmean %+.4f  gain %+.3f dB'
                     % (delta.mean() / args.gain, rec['gain']), fontsize=7.8)
        ax = axes[re_, 4]
        ax.axis('off')
        ax.text(0.0, 0.5,
                'this pair\n\nv2      %.2f dB\nrefiner %.2f dB\n\ndelta   %+.3f dB\n'
                'motion  %+.2f dB' % (rec['p2'], rec['pr'], rec['gain'],
                                      rec['prm'] - rec['p2m']),
                fontsize=8, va='center')

    # The mean is carried by a few pairs; the median says so.  Both go in.
    g = np.array([r['gain'] for r in recs])
    ax = fig.add_axes([0.06, 0.035, 0.90, 0.085])
    ax.hist(np.clip(g, -1.0, 1.0), bins=40, color='#4a6fa5', edgecolor='none')
    ax.axvline(0, color='#444', lw=1.0)
    ax.axvline(np.median(g), color='#c0392b', lw=1.5,
               label='median %+.3f' % np.median(g))
    ax.axvline(g.mean(), color='#e08a1e', lw=1.5, ls='--',
               label='mean %+.3f' % g.mean())
    ax.set_xlim(-1.0, 1.0)
    ax.set_yticks([])
    ax.legend(fontsize=8, frameon=False, loc='upper left')
    ax.tick_params(labelsize=7.5)
    ax.set_xlabel('per-pair PSNR gain of the refiner over v2 (dB, clipped to '
                  '+-1); %d of %d pairs above zero, largest %+.2f'
                  % (int((g > 0).sum()), len(g), g.max()), fontsize=8.5)

    if args.clip:
        title = ('%s  |  pairs shown: %s  |  over all %d pairs: v2 %.3f dB, '
                 'refiner %.3f dB, gain %+.3f'
                 % (picks[0]['s'],
                    ', '.join('a0=%d %+.2f dB' % (r['a0'], r['gain'])
                              for r in picks),
                    len(g), np.mean([r['p2'] for r in recs]),
                    np.mean([r['pr'] for r in recs]), g.mean()))
    else:
        title = ('%d pairs, gain %+.3f dB mean, median %+.3f, %d/%d wins  |  '
                 'top row: largest gain, bottom: smallest (%.2f dB)'
                 % (len(recs), g.mean(), np.median(g),
                    int((g > 0).sum()), len(recs), picks[-1]['gain']))
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0.13, 1, 0.96])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=140)
    print('saved', args.out)
    print('gain quantiles 5/25/50/75/95: %s'
          % ' '.join('%+.3f' % v for v in np.quantile(g, [0.05, 0.25, 0.5, 0.75, 0.95])))
    print('pairs with |gain| > 1 dB: %d' % int((np.abs(g) > 1).sum()))
    gm = np.array([r['prm'] - r['p2m'] for r in recs])
    dm = np.array([r['p2m'] - r['pfm'] for r in recs])
    print('motion region: gain %+.3f mean, median %+.3f, %d/%d wins, '
          'corr(gain, v2-floor) %+.3f'
          % (gm.mean(), np.median(gm), int((gm > 0).sum()), len(gm),
             np.corrcoef(gm, dm)[0, 1]))
    both = (g < 0) & (gm > 0)
    print('pairs where full-image PSNR drops but the motion region improves: '
          '%d/%d (mean full %+.3f, mean motion %+.3f)'
          % (both.sum(), len(g), g[both].mean() if both.any() else 0.0,
             gm[both].mean() if both.any() else 0.0))
    for rec in picks:
        print('%-10s a0=%d  v2 %.3f  ref %.3f  delta %+.3f  mot %+.3f'
              % (rec['s'], rec['a0'], rec['p2'], rec['pr'], rec['gain'],
                 rec['prm'] - rec['p2m']))


if __name__ == '__main__':
    main()
