"""One pair, exactly five things: the anchors, the target, the output before and
after the sub-pixel flow correction, their errors on one shared heatmap scale,
and where the metric is computed.

Layout is fixed -- it is the figure the paper uses:

  row 1   visible A | infrared A | visible N | infrared N | GT
  row 2   before correction | after correction | error before | error after | metric region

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
    bot = fig.add_gridspec(2, 1, hspace=0.20)[1].subgridspec(1, 5, wspace=0.06)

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

    # ---------- row 2: the two outputs, their errors, where it is scored
    for j, (name, img) in enumerate([
            ('BEFORE flow correction\nPSNR %.2f   motion %.2f' % (pb, mb_), before),
            ('AFTER flow correction\nPSNR %.2f   motion %.2f' % (pa, ma_), after)]):
        ax = fig.add_subplot(bot[0, j])
        ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
        ax.contour(reg.astype(np.float32), levels=[0.5], colors='#00e07a',
                   linewidths=0.8, alpha=0.75)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=9.5)
        if j == 0:
            ax.set_ylabel('output', fontsize=9)

    # Error heatmaps.  ONE scale for both panels, one shared colourbar: a
    # per-panel autoscale would make the two look equally bad no matter what the
    # correction did.  gamma 0.7 lifts the midtones (median error 0.004 against
    # edge error 0.05 reads as black at gamma 1) and does not move zero.
    from matplotlib.colors import PowerNorm
    yb, ya = y_np(np.clip(before, 0, 1)), y_np(np.clip(after, 0, 1))
    eb, ea = np.abs(yb - g), np.abs(ya - g)
    vmax = float(np.quantile(np.maximum(eb, ea), 0.99))
    norm = PowerNorm(gamma=0.7, vmin=0.0, vmax=vmax)
    axes = []
    for j, (name, e, ttl) in enumerate([
            ('error  |before - GT|', eb,
             'error  |before - GT|\nMAE %.4f   p95 %.4f\nshared 0-%.3f, gamma 0.70'
             % (eb.mean(), np.quantile(eb, 0.95), vmax)),
            ('error  |after - GT|', ea,
             'error  |after - GT|\nMAE %.4f (%+.1f%%)\nPSNR %+.3f   mot %+.2f'
             % (ea.mean(), 100 * (ea.mean() - eb.mean()) / max(eb.mean(), 1e-9),
                pa - pb, ma_ - mb_))]):
        ax = fig.add_subplot(bot[0, 2 + j])
        im = ax.imshow(e, cmap='inferno', norm=norm, interpolation='nearest')
        ax.contour(reg.astype(np.float32), levels=[0.5], colors='#2ee6c8',
                   linewidths=0.45, alpha=0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(ttl, fontsize=8.6)
        axes.append(ax)
    cb = fig.colorbar(im, ax=axes, fraction=0.035, pad=0.015)
    cb.ax.tick_params(labelsize=7)
    # no axis label: the note lives in the left title where it cannot be cropped
    # by the neighbouring panel

    ax = fig.add_subplot(bot[0, 4])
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
