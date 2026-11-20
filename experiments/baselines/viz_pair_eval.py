"""One pair, exactly five things: the anchors, the target, the output before and
after the sub-pixel flow correction, which of GT / before / after owns each
edge, and where the metric is computed.

Layout is fixed -- it is the figure the paper uses:

  row 1   visible A | infrared A | visible N | infrared N | GT
  row 2   before correction | after correction | three-way overlay | metric region

Every panel carries its own number.  Nothing is reported in a table elsewhere:
the claim is sub-pixel, and a sub-pixel claim is only credible next to the map
that shows where the pixels went.

Run from the repository root, on the machine that holds the data:

    PYTHONPATH=. python experiments/baselines/viz_pair_eval.py \
        --scene 1230_1154 --a0 80

The score is eval_tau's: GT = max(Yvis, Yir) at the true middle frame,
PSNR over the whole frame and over the top-quartile |tau*f01| region.
"""
import argparse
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

GREY = dict(cmap='gray', vmin=0, vmax=1, interpolation='nearest')


def forward(model, v0, i0, v1, i1, tau):
    """Output, naive floor built from the same flow, refiner field, motion."""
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
        mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
    floor = maxy(0.5 * (np_img(w0) + np_img(wn)), 0.5 * (ia0 + ia1))
    return np_img(pred), floor, d, mag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--a0', type=int, default=80)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--before', default='save/run_tri_v2/best.pth')
    ap.add_argument('--beforecfg', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--after', default='save/run_tri_refine/best.pth')
    ap.add_argument('--aftercfg', default='configs/train/train-m3svd-tri-refine.yaml')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    mb = load_model(args.before, args.beforecfg, 'cuda').eval()
    ma = load_model(args.after, args.aftercfg, 'cuda').eval()

    s, a0 = args.scene, args.a0
    a1, tm = a0 + args.gap, a0 + args.gap // 2
    tau = (tm - a0) / float(a1 - a0)
    v0, v1 = tensor(path(s, 'vis', a0), 'cuda'), tensor(path(s, 'vis', a1), 'cuda')
    i0, i1 = tensor(path(s, 'ir', a0), 'cuda'), tensor(path(s, 'ir', a1), 'cuda')
    before, floor, _, mag = forward(mb, v0, i0, v1, i1, tau)
    after, _, d, _ = forward(ma, v0, i0, v1, i1, tau)

    g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
    msk = mag >= float(np.quantile(mag, 0.75))
    reg = main_regions(msk)

    yb, ya = y_np(before), y_np(after)
    eb, ea = np.abs(yb - g), np.abs(ya - g)
    pb, pa = psnr(yb, g), psnr(ya, g)
    mb_, ma_ = psnr(yb[msk], g[msk]), psnr(ya[msk], g[msk])

    fig = plt.figure(figsize=(15.6, 7.4))
    top = fig.add_gridspec(2, 1, hspace=0.20)[0].subgridspec(1, 5, wspace=0.06)
    bot = fig.add_gridspec(2, 1, hspace=0.20)[1].subgridspec(1, 4, wspace=0.06)

    # ---------- row 1: what the model receives, and the target
    row1 = [('visible  t=%d' % a0, arr(path(s, 'vis', a0))),
            ('infrared  t=%d' % a0, arr(path(s, 'ir', a0))),
            ('visible  t=%d' % a1, arr(path(s, 'vis', a1))),
            ('infrared  t=%d' % a1, arr(path(s, 'ir', a1)))]
    for j, (name, img) in enumerate(row1):
        ax = fig.add_subplot(top[0, j])
        ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title('anchor %s  %s' % ('A' if j < 2 else 'N', name), fontsize=9)
        if j == 0:
            ax.set_ylabel('%s   a0=%d  gap=%d  tau=%.2f' % (s, a0, args.gap, tau),
                          fontsize=9)
    ax = fig.add_subplot(top[0, 4])
    ax.imshow(g, **GREY)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('GT = max(Yvis, Yir)  t=%d\nnever given to the model' % tm,
                 fontsize=9)

    # ---------- row 2: before, after, what changed, where it is scored
    for j, (name, img, p, pm) in enumerate([
            ('BEFORE flow correction\nPSNR %.2f   motion %.2f' % (pb, mb_), before, pb, mb_),
            ('AFTER flow correction\nPSNR %.2f   motion %.2f' % (pa, ma_), after, pa, ma_)]):
        ax = fig.add_subplot(bot[0, j])
        ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
        ax.contour(reg.astype(np.float32), levels=[0.5], colors='#00e07a',
                   linewidths=0.8, alpha=0.75)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=9.5)
        if j == 0:
            ax.set_ylabel('output', fontsize=9)

    # Three-way overlay: R = GT, G = before, B = after.  Agreement is grey;
    # colour appears only where an edge sits in one image and not the others,
    # which is what a sub-pixel displacement looks like.  The signed difference
    # map it replaces said how much the error changed but not who moved where.
    ax = fig.add_subplot(bot[0, 2])
    yb, ya = y_np(np.clip(before, 0, 1)), y_np(np.clip(after, 0, 1))
    tri = np.stack([g, yb, ya], axis=-1)
    mid = tri.mean(axis=2, keepdims=True)
    amp = 3.2
    # A faint GT greyscale stays underneath, so the reader still knows what is
    # being looked at; the colour is the disagreement added on top of it.
    tri = np.clip(0.55 * g[..., None] + amp * (tri - mid), 0, 1)
    ax.imshow(tri, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('three-way overlay x%.1f   R=GT  G=before  B=after\n'
                 'grey=agree   magenta=after met GT\n'
                 'yellow=after lost GT   cyan=both off\n'
                 'MAE %.4f->%.4f (%+.1f%%)   PSNR %+.3f   mot %+.2f'
                 % (amp, eb.mean(), ea.mean(),
                    100 * (ea.mean() - eb.mean()) / eb.mean(),
                    pa - pb, ma_ - mb_), fontsize=8.2)

    ax = fig.add_subplot(bot[0, 3])
    ax.imshow(np.clip(before, 0, 1), interpolation='nearest')
    ax.imshow(np.where(reg, 1.0, np.nan), cmap='autumn', alpha=0.30,
              interpolation='nearest')
    ax.contour(reg.astype(np.float32), levels=[0.5], colors='#ff2d00',
               linewidths=1.2)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('metric region\n|tau*f01| top quartile', fontsize=9)

    fig.suptitle('%s  a0=%d  |  anchors, target, and the effect of the sub-pixel '
                 'flow correction' % (s, a0), fontsize=12)
    out = args.out or 'results_viz/refine/pair_%s_a%04d.png' % (s, a0)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches='tight')
    print('saved', out)
    print('%s a0=%d  before %.3f/%.3f  after %.3f/%.3f  delta %+.3f/%+.3f  '
          'MAE %.4f->%.4f  RMSE %.4f->%.4f'
          % (s, a0, pb, mb_, pa, ma_, pa - pb, ma_ - mb_, eb.mean(), ea.mean(),
             np.sqrt((eb ** 2).mean()), np.sqrt((ea ** 2).mean())))


if __name__ == '__main__':
    main()
