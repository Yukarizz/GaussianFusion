"""The same clip, five ways, with the number on every panel.

Rows: the image, then |prediction - GT| * gain.  Columns: ours, DCEvo given only
the anchors (our condition), DCEvo given the real middle frame (the upper
bound), CDDFuse given only the anchors, and the naive maxY fusion.

The two clips printed are picked from the csv -- the one where our margin over
DCEvo[P2] is largest and the one where it is smallest -- so the figure cannot
quietly show only the good case.
"""
import argparse
import csv
import glob
import os

import numpy as np
import torch

import eval_tau as E
from eval_tau import (path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr,
                      main_regions, D)
from baselines_m3svd import build
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp

COLS = [('ours', 'ours', '#c0392b'),
        ('dcevo', 'P2', '#2b7bba'),
        ('dcevo', 'P1', '#8c8c8c'),
        ('cddfuse', 'P2', '#7b4fa0')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default='results_viz/baselines/rows_lsq.csv')
    ap.add_argument('--clip', default='', help='scene:a0; default = auto pick 2')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--gain', type=float, default=4.0)
    ap.add_argument('--out', default='results_viz/baselines/fig3_clips.png')
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.csv)))
    ours = {(r['scene'], r['a0']): float(r['psnr'])
            for r in rows if r['method'] == 'ours'}
    dce = {(r['scene'], r['a0']): float(r['psnr']) for r in rows
           if r['method'] == 'dcevo' and r['protocol'] == 'P2'}
    diff = {k: ours[k] - dce[k] for k in ours if k in dce}

    if args.clip:
        picks = [tuple(args.clip.split(':'))]
    else:
        ks = sorted(diff, key=diff.get)
        picks = [ks[len(ks) // 2], ks[0]]            # typical, worst

    dev = 'cuda'
    model = load_model('save/run_tri_v2/best.pth',
                       'configs/train/train-m3svd-tri-v2.yaml', dev).eval()
    bl = {n: build(n, dev) for n, _, _ in COLS if n != 'ours'}

    fig_rows = []
    for (s, a0) in picks:
        a0 = int(a0)
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        a1, tm = a0 + args.gap, a0 + args.gap // 2
        tau = (tm - a0) / float(a1 - a0)
        v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
        i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
        with torch.inference_mode():
            model.arm_flow_selfsup()
            pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
            tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
            t1 = torch.full((1,), tau, device=dev)
            f01, f10, mk, im = model.rife(v0, v1, t1, return_mask=True,
                                          return_image=True)
            if01, if10 = model.rife(i0, i1, t1)
            ia0 = np_img(flow_warp(i0, -tt * if01))
            ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
            mag = (tt * f01).norm(dim=1)[0].cpu().numpy()

        vis_gt, ir_gt = arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm))
        g = maxy_y(vis_gt, ir_gt)
        msk = mag >= float(np.quantile(mag, 0.75))
        reg = main_regions(msk)
        inp = {'P1': (y_np(vis_gt), y_np(ir_gt)),
               'P2': (y_np(np_img(im)), y_np(0.5 * (ia0 + ia1)))}

        panels = [('ours', np_img(pred))]
        for name, proto, _ in COLS[1:]:
            panels.append(('%s %s' % (name, proto), bl[name](*inp[proto])))
        panels.append(('maxY(avg)', maxy(
            0.5 * (np_img(flow_warp(v0, -tt * f01)) +
                   np_img(flow_warp(v1, -((1 - tt) * f10)))),
            0.5 * (ia0 + ia1))))
        fig_rows.append((s, a0, g, msk, panels))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy import ndimage as ndi

    fig, axes = plt.subplots(2 * len(fig_rows), 6,
                             figsize=(3.0 * 6, 2.55 * 2 * len(fig_rows)))
    if len(fig_rows) == 1:
        axes = axes[None]
    for r, (s, a0, g, msk, panels) in enumerate(fig_rows):
        ri, re_ = 2 * r, 2 * r + 1
        axes[ri, 5].axis('off')
        axes[ri, 5].text(0, 0.5, '%s\na0=%d\nmotion contour\nis the metric region'
                         % (s, a0), fontsize=8, va='center')
        for j, (name, img) in enumerate(panels):
            py = y_np(img) if img.ndim == 3 else img
            v = psnr(py, g)
            vm = psnr(py[msk], g[msk])
            ax = axes[ri, j]
            py = np.asarray(py, dtype=np.float32).squeeze()
            assert py.ndim == 2, (name, py.shape)
            ax.imshow(np.repeat(np.clip(py, 0, 1)[..., None], 3, axis=2),
                      interpolation='nearest', vmin=0, vmax=1)
            ax.contour(reg.astype(np.float32), levels=[0.5], colors='#00e07a',
                       linewidths=0.8, alpha=0.65)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title('%s\nPSNR %.2f  mot %.2f' % (name, v, vm), fontsize=7.8)
            ax = axes[re_, j]
            e = np.abs(py - g) * args.gain
            ax.imshow(np.clip(e, 0, 0.4), cmap='inferno', vmin=0, vmax=0.4,
                      interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title('|err| x%g  mean %.4f' % (args.gain, np.abs(py - g).mean()),
                         fontsize=7.0)
        axes[re_, 5].axis('off')
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print('saved', args.out)
    for s, a0, g, msk, panels in fig_rows:
        print('%s a0=%d  ' % (s, a0) + '  '.join(
            '%s %.2f' % (n, psnr(y_np(i) if i.ndim == 3 else i, g))
            for n, i in panels))


if __name__ == '__main__':
    main()
