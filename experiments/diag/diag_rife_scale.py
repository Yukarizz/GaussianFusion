"""Is the large-displacement tail of the target real, or is it RIFE failing at the
same place we are trying to fix?

The supervision is RIFE(out_before, GT).  If RIFE cannot match a 10+ px
displacement at full resolution, the target is wrong exactly where the
correction matters most -- the head would be trained to reproduce the failure.

Two measurements, because they distinguish the two explanations:

  1. Binning.  Split pixels by |target|, and ask whether warping by the target
     actually reduces the error inside each bin.  A bin whose error goes UP is a
     bin where the target is not a displacement, it is noise.

  2. Coarse-to-fine.  Run the same RIFE at 1/2 and 1/4 resolution and scale the
     flow back up.  A large displacement that full-resolution RIFE misses is
     small at 1/4, so if the coarse flow wins on the large-|target| pixels, the
     failure is a capture-range problem, not a bad target.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from eval_tau import path, arr, tensor, y_np, np_img, maxy, maxy_y, D
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp

BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9)]


def luma(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def flow_at(model, a, b, scale):
    """RIFE f01 between two 3-channel images, at 1/scale, returned in full px."""
    if scale > 1:
        h, w = a.shape[-2] // scale, a.shape[-1] // scale
        a = F.interpolate(a, size=(h, w), mode='bilinear', align_corners=False)
        b = F.interpolate(b, size=(h, w), mode='bilinear', align_corners=False)
    t = torch.full((a.shape[0],), 0.5, device=a.device, dtype=a.dtype)
    with torch.no_grad():
        f01, _ = model.rife(a, b, t)
    if scale > 1:
        f01 = F.interpolate(f01, size=(a.shape[-2] * scale, a.shape[-1] * scale),
                            mode='bilinear', align_corners=False) * scale
    return f01


def psnr_np(x, g):
    mse = float(((x - g) ** 2).mean())
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_refine/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-refine.yaml')
    ap.add_argument('--clips', type=int, default=15)
    ap.add_argument('--out', default='results_viz/refine/rife_scale.png')
    args = ap.parse_args()

    m = load_model(args.ckpt, args.config, 'cuda').eval()
    rows, binacc = [], {b: [0, 0.0, 0.0, 0.0, 0.0] for b in BINS}

    clips = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.clips]
    for s in clips:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < 10:
            continue
        a0 = max(1, (n - 8) // 2)
        a1, tm = a0 + 8, a0 + 4
        v0, v1 = tensor(path(s, 'vis', a0), 'cuda'), tensor(path(s, 'vis', a1), 'cuda')
        i0, i1 = tensor(path(s, 'ir', a0), 'cuda'), tensor(path(s, 'ir', a1), 'cuda')
        vg, ig = tensor(path(s, 'vis', tm), 'cuda'), tensor(path(s, 'ir', tm), 'cuda')
        with torch.inference_mode():
            m.arm_flow_selfsup()
            m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
            pre = m._pre_refine.float()
            dh = m._res_pred.float()
        p3 = luma(pre).repeat(1, 3, 1, 1).clamp(0, 1)
        g3 = torch.maximum(luma(vg), ig[:, 0:1]).repeat(1, 3, 1, 1).clamp(0, 1)

        f1 = flow_at(m, p3, g3, 1)
        f2 = flow_at(m, p3, g3, 2)
        f4 = flow_at(m, p3, g3, 4)
        yp = luma(pre)[0, 0].cpu().numpy()
        gg = g3[:, 0:1][0, 0].cpu().numpy()
        out = {'clip': s, 'base': psnr_np(yp, gg)}
        for name, f in (('s1', f1), ('s2', f2), ('s4', f4)):
            w = flow_warp(pre, -f)
            out[name] = psnr_np(luma(w)[0, 0].cpu().numpy(), gg)
        rows.append(out)

        # per-bin effect of the full-resolution target
        mag = f1[0].norm(dim=0).cpu().numpy().ravel()
        w1 = luma(flow_warp(pre, -f1))[0, 0].cpu().numpy().ravel()
        w4 = luma(flow_warp(pre, -f4))[0, 0].cpu().numpy().ravel()
        wh = luma(flow_warp(pre, -dh))[0, 0].cpu().numpy().ravel()
        eb = np.abs(yp.ravel() - gg.ravel())
        e1 = np.abs(w1 - gg.ravel())
        e4 = np.abs(w4 - gg.ravel())
        eh = np.abs(wh - gg.ravel())
        for b in BINS:
            sel = (mag >= b[0]) & (mag < b[1])
            if sel.sum() == 0:
                continue
            binacc[b][0] += int(sel.sum())
            binacc[b][1] += float(eb[sel].sum())
            binacc[b][2] += float(e1[sel].sum())
            binacc[b][3] += float(e4[sel].sum())
            binacc[b][4] += float(eh[sel].sum())

    r = np.array([[x['base'], x['s1'], x['s2'], x['s4']] for x in rows])
    tot = sum(v[0] for v in binacc.values())
    print('clips %d' % len(r))
    print('%-22s %7s' % ('', 'PSNR'))
    for i, name in enumerate(['before any warp', 'RIFE full res',
                              'RIFE at 1/2', 'RIFE at 1/4']):
        print('%-22s %7.3f   (delta vs before %+.3f)'
              % (name, r[:, i].mean(), r[:, i].mean() - r[:, 0].mean()))
    print()
    print('bin of |target|     pixels      |err| before   after f1   after f4'
          '   f1 delta   head delta')
    for b in BINS:
        c, e0, e1, e4, eh = binacc[b]
        if c == 0:
            continue
        print('%5.2f - %-6s  %6.2f%%     %.4f        %.4f      %.4f     %+.4f   %+.4f'
              % (b[0], ('%.2f' % b[1]) if b[1] < 1e8 else 'inf',
                 100 * c / tot, e0 / c, e1 / c, e4 / c, (e1 - e0) / c,
                 (eh - e0) / c))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    labels = [('%5.2f-%s' % (b[0], ('%.2f' % b[1]) if b[1] < 1e8 else 'inf'))
              for b in BINS if binacc[b][0] > 0]
    ds = [(binacc[b][2] - binacc[b][1]) / binacc[b][0] for b in BINS if binacc[b][0] > 0]
    d4 = [(binacc[b][3] - binacc[b][1]) / binacc[b][0] for b in BINS if binacc[b][0] > 0]
    x = np.arange(len(labels))
    axes[0].bar(x - 0.2, ds, 0.4, color='#2b7bba', label='target at full res')
    axes[0].bar(x + 0.2, d4, 0.4, color='#e08a1e', label='target at 1/4')
    axes[0].axhline(0, color='#444', lw=1.0)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8, rotation=20)
    axes[0].set_xlabel('|target flow| bin (px)')
    axes[0].set_ylabel('error removed by warping (negative = worse)')
    axes[0].set_title('is the target a displacement, or noise?\n'
                      'below zero means warping by it damages the image', fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].grid(axis='y', alpha=0.25, lw=0.6)

    axes[1].plot(r[:, 0], r[:, 1], 'o', color='#2b7bba', label='full res')
    axes[1].plot(r[:, 0], r[:, 2], 's', color='#7b4fa0', label='1/2')
    axes[1].plot(r[:, 0], r[:, 4 - 1], '^', color='#e08a1e', label='1/4')
    lo = min(r.min(), 0)
    hi = r.max()
    axes[1].plot([lo, hi], [lo, hi], ls='--', color='#444', lw=1.0)
    axes[1].set_xlabel('PSNR before any warp (dB)')
    axes[1].set_ylabel('PSNR after warping by the target (dB)')
    axes[1].set_title('per clip: does a coarser estimate capture what full res misses?',
                      fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)
    axes[1].grid(alpha=0.25, lw=0.6)
    fig.suptitle('RIFE-based supervision: full res %.3f, 1/2 %.3f, 1/4 %.3f dB '
                 '(before any warp %.3f)' % (r[:, 1].mean(), r[:, 2].mean(),
                                             r[:, 3].mean(), r[:, 0].mean()),
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print('saved', args.out)


if __name__ == '__main__':
    main()
