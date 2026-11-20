"""One pair of the bus clip, read left to right as the evidence chain.

Row 1  the four anchors the model actually receives (vis/ir at both ends) and
       the frame it never receives but is scored against.
Row 2  the output before and after the sub-pixel flow correction, then the two
       error maps and the difference between them.
Row 3  the flow the correction applied, where the metric region is, and the
       numbers for this pair.

The error maps are gamma-brightened so that the small residuals are visible;
the gain and the vmax are written on the panel so the brightness cannot be read
as more than it is.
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

GREY = dict(cmap='gray', vmin=0, vmax=1, interpolation='nearest')
HOT = dict(cmap='inferno', vmin=0, vmax=1, interpolation='nearest')


def forward(model, v0, i0, v1, i1, tau):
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
    ap.add_argument('--a0', type=int, default=1)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--gain', type=float, default=8.0)
    ap.add_argument('--gamma', type=float, default=0.55)
    ap.add_argument('--vmax', type=float, default=0.25)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    m2 = load_model('save/run_tri_v2/best.pth',
                    'configs/train/train-m3svd-tri-v2.yaml', 'cuda').eval()
    mr = load_model('save/run_tri_refine/best.pth',
                    'configs/train/train-m3svd-tri-refine.yaml', 'cuda').eval()

    s, a0 = args.scene, args.a0
    a1, tm = a0 + args.gap, a0 + args.gap // 2
    tau = (tm - a0) / float(a1 - a0)
    v0, v1 = tensor(path(s, 'vis', a0), 'cuda'), tensor(path(s, 'vis', a1), 'cuda')
    i0, i1 = tensor(path(s, 'ir', a0), 'cuda'), tensor(path(s, 'ir', a1), 'cuda')
    before, floor, _, mag = forward(m2, v0, i0, v1, i1, tau)
    after, _, d, _ = forward(mr, v0, i0, v1, i1, tau)

    g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
    msk = mag >= float(np.quantile(mag, 0.75))
    reg = main_regions(msk)

    yb, ya = y_np(before), y_np(after)
    eb, ea = np.abs(yb - g), np.abs(ya - g)
    pf, pb, pa = (psnr(y_np(floor), g), psnr(yb, g), psnr(ya, g))
    mf, mb, ma = (psnr(y_np(floor)[msk], g[msk]), psnr(yb[msk], g[msk]),
                  psnr(ya[msk], g[msk]))

    def hot(ax, e, title):
        ax.imshow(np.clip((e * args.gain / args.vmax) ** args.gamma, 0, 1), **HOT)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=8.2)

    fig = plt.figure(figsize=(15.6, 10.4))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.0, 1.0, 1.0],
                          hspace=0.16, wspace=0.05)

    # ---- row 1: the four anchors and the target
    anchors = [('anchor A  visible  t=%d' % a0, arr(path(s, 'vis', a0)), 'rgb'),
               ('anchor A  infrared  t=%d' % a0, arr(path(s, 'ir', a0)), 'ir'),
               ('anchor N  visible  t=%d' % a1, arr(path(s, 'vis', a1)), 'rgb'),
               ('anchor N  infrared  t=%d' % a1, arr(path(s, 'ir', a1)), 'ir')]
    for j, (name, img, kind) in enumerate(anchors):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=8.2)
        if j == 0:
            ax.set_ylabel('%s   tau=%.2f' % (s, tau), fontsize=9)
    ax = fig.add_subplot(gs[0, 4])
    ax.imshow(g, **GREY)
    ax.contour(reg.astype(np.float32), levels=[0.5], colors='#00e07a',
               linewidths=0.8, alpha=0.75)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('GT  max(Yvis, Yir)  t=%d\nnever given to the model' % tm,
                 fontsize=8.2)

    # ---- row 2: before / after / three error panels
    for j, (name, img, p, pm) in enumerate([
            ('BEFORE flow correction\nPSNR %.2f  mot %.2f' % (pb, mb), before, pb, mb),
            ('AFTER flow correction\nPSNR %.2f  mot %.2f' % (pa, ma), after, pa, ma)]):
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(np.clip(img, 0, 1), interpolation='nearest')
        ax.contour(reg.astype(np.float32), levels=[0.5], colors='#00e07a',
                   linewidths=0.8, alpha=0.75)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(name, fontsize=8.5)
        if j == 0:
            ax.set_ylabel('output', fontsize=9)

    hot(fig.add_subplot(gs[1, 2]), eb,
        '|error| BEFORE  x%g\nmean %.4f  rmse %.4f  peak %.3f'
        % (args.gain, eb.mean(), np.sqrt((eb ** 2).mean()), eb.max()))
    hot(fig.add_subplot(gs[1, 3]), ea,
        '|error| AFTER   x%g\nmean %.4f  rmse %.4f  peak %.3f'
        % (args.gain, ea.mean(), np.sqrt((ea ** 2).mean()), ea.max()))

    ax = fig.add_subplot(gs[1, 4])
    delta = eb - ea
    ax.imshow(np.clip(delta / 0.02, -1, 1), cmap='RdBu_r', vmin=-1, vmax=1,
              interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('error removed, blue = better\nMAE %+.4f (%.1f%%)   PSNR %+.3f dB'
                 % (delta.mean(), 100 * delta.mean() / eb.mean(), pa - pb),
                 fontsize=8)

    # ---- row 3: the flow, the metric region, the numbers
    ax = fig.add_subplot(gs[2, 0])
    im = ax.imshow(d, cmap='magma', vmin=0, vmax=0.3, interpolation='nearest')
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('flow applied by the correction\nmedian %.3f px  p95 %.3f  max %.2f'
                 % (np.median(d), np.quantile(d, 0.95), d.max()), fontsize=8.2)
    cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6.5)

    ax = fig.add_subplot(gs[2, 1])
    ax.imshow(g, **GREY)
    ax.imshow(np.where(reg, 1.0, np.nan), cmap='autumn', alpha=0.35,
              interpolation='nearest')
    ax.contour(reg.astype(np.float32), levels=[0.5], colors='#ff2d00',
               linewidths=1.1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('metric region  (|tau*f| top quartile)\nthe "mot" number is '
                 'computed here only', fontsize=8.2)

    ax = fig.add_subplot(gs[2, 2:])
    ax.axis('off')
    ax.text(0.02, 0.92,
            '%s   a0=%d  a1=%d  GT frame t=%d  tau=%.2f\n\n'
            '                        full     motion      MAE      RMSE\n'
            'naive maxY(avg)      %7.2f   %7.2f\n'
            'before correction    %7.2f   %7.2f   %7.4f   %7.4f\n'
            'after  correction    %7.2f   %7.2f   %7.4f   %7.4f\n\n'
            'delta (after-before) %+7.3f   %+7.3f   %+7.4f   %+7.4f\n'
            'delta (before-floor) %+7.3f   %+7.3f\n\n'
            'flow median %.3f px, %d%% of pixels move less than 0.2 px\n'
            'peak error %.3f -> %.3f; MAE and PSNR can disagree, both are shown'
            % (s, a0, a1, tm, tau, pf, mf, pb, mb, eb.mean(),
               np.sqrt((eb ** 2).mean()), pa, ma, ea.mean(),
               np.sqrt((ea ** 2).mean()), pa - pb, ma - mb,
               ea.mean() - eb.mean(),
               float(np.sqrt((ea ** 2).mean()) - np.sqrt((eb ** 2).mean())),
               pb - pf, mb - mf,
               float(np.median(d)), int((d < 0.2).mean() * 100),
               eb.max(), ea.max()),
            fontsize=9.5, family='monospace', va='top')

    fig.suptitle('Bus clip, one pair: the four anchors, the target, and what the '
                 'sub-pixel flow correction moved  |  %s a0=%d'
                 % (s, a0), fontsize=12)
    out = args.out or 'results_viz/refine/bus_a0%d.png' % a0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches='tight')
    print('saved', out)
    print('%s a0=%d | floor %.3f/%.3f  before %.3f/%.3f  after %.3f/%.3f  '
          'delta %+.3f/%+.3f' % (s, a0, pf, mf, pb, mb, pa, ma,
                                 pa - pb, ma - mb))


if __name__ == '__main__':
    main()
