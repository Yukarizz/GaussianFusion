"""What the sub-pixel head is asked to represent, and what it cannot.

The head emits tanh(x) * 1.0 px. That is a hard cap: any residual larger than
1 px is unrepresentable, no matter how well the head is trained. This measures
how often that happens and how much of the recoverable error sits out there --
if the answer is "a few pixels, no gain", the cap is fine and a bounded output
is the right parametrisation. If the tail carries most of the gain, the output
has to be able to leave the unit ball, and that is a geometry decision, not a
capacity decision.

Target = RIFE(out_pre, GT, t=0.5) full displacement, the one used in training.

For each clip it reports:
  |t| quantiles                       how tail-heavy the target is
  share of pixels above 0.5 / 1 / 2 px
  full oracle gain                    PSNR after warping by the whole field
  truncated oracle gain               PSNR after warping by the field clipped
                                      to the cap, i.e. what a bounded head can
                                      ever reach
"""
import argparse
import glob
import os

import numpy as np
import torch

from eval_tau import path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr, D
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp

CAPS = [0.5, 1.0, 2.0, 4.0]


def warp_by(y, d):
    """Warp a HxW luma image by a (2,H,W) displacement in pixels."""
    t = torch.from_numpy(np.ascontiguousarray(d)).float()[None].cuda()
    yy = torch.from_numpy(np.ascontiguousarray(y)).float()[None, None].cuda()
    return np_img(flow_warp(yy, -t))[..., 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--clips', type=int, default=15)
    ap.add_argument('--gap', type=int, default=8)
    args = ap.parse_args()

    model = load_model(args.ckpt, args.config, 'cuda').eval()
    dev = 'cuda'
    rows = []
    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.clips]
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        a0 = max(1, (n - args.gap) // 2)
        a1, tm = a0 + args.gap, a0 + args.gap // 2
        v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
        i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
        with torch.inference_mode():
            out = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
        y = y_np(np_img(out))
        g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))

        # RIFE between the frame we produced and the frame we wanted: f01 is the
        # displacement from out to GT, which is what the head is supervised on.
        t = torch.full((1,), 0.5, device=dev)
        o8 = torch.from_numpy(y).float()[None, None].repeat(1, 3, 1, 1).cuda()
        g8 = torch.from_numpy(g).float()[None, None].repeat(1, 3, 1, 1).cuda()
        f01, _ = model.rife(o8, g8, t)
        d = f01[0].cpu().numpy()
        mag = np.hypot(d[0], d[1])

        base = psnr(y, g)
        full = psnr(warp_by(y, d), g)
        rec = dict(s=s, mag=mag, base=base, full=full)
        for c in CAPS:
            sc = np.minimum(1.0, c / np.maximum(mag, 1e-8))
            rec['cap%.1f' % c] = psnr(warp_by(y, d * sc[None]), g)
        rows.append(rec)

    q = np.quantile(np.concatenate([r['mag'] for r in rows]), [0.5, 0.9, 0.95, 0.99, 0.999])
    print('clips %d   |target| median %.3f  p90 %.3f  p95 %.3f  p99 %.3f  p99.9 %.3f'
          % (len(rows), *q))
    for c in CAPS:
        sh = np.mean([(r['mag'] > c).mean() for r in rows])
        print('  share of pixels above %.1f px: %.2f%%' % (c, 100 * sh))

    base = np.mean([r['base'] for r in rows])
    full = np.mean([r['full'] for r in rows])
    print('\nno warp          %.3f' % base)
    print('full field       %.3f   oracle gain %+.3f' % (full, full - base))
    for c in CAPS:
        v = np.mean([r['cap%.1f' % c] for r in rows])
        print('clipped at %.1f px %.3f   gain %+.3f   (keeps %.0f%% of the oracle)'
              % (c, v, v - base, 100 * (v - base) / (full - base)))
    print('\nper clip, fraction of the oracle gain recovered by a 1 px cap:')
    for r in rows:
        g_full = r['full'] - r['base']
        g_cap = r['cap1.0'] - r['base']
        print('  %-10s %+.3f -> %+.3f  (%3.0f%%)   |t| p95 %.2f'
              % (r['s'], g_full, g_cap,
                 100 * g_cap / g_full if abs(g_full) > 1e-6 else float('nan'),
                 np.quantile(r['mag'], 0.95)))


if __name__ == '__main__':
    main()
