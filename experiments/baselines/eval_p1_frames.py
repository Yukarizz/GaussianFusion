"""P1: single-image fusion methods, evaluated on every interior frame.

The protocol is fusion-then-interpolate, which is the opposite order from what
the earlier baseline table did:

  for frame i, with anchors a = i-1 and b = i+1
      F_a = fuse(vis_a, ir_a)          one call, both modalities
      F_b = fuse(vis_b, ir_b)          one call, both modalities
      pred = RIFE(F_a, F_b) at tau=0.5
  GT   = max(Y_vis_i, Y_ir_i)          the frame that exists but was not given

So the method never sees frame i.  Every interior frame of every test clip is a
GT, [1, t-1], not a sampled subset -- the anchors move with i, so a clip of n
frames yields n-2 independent evaluations.

Ours enters this group with the same information: anchors a and b only, tau=0.5.

Note the temporal gap here is 2 frames, not 8.  Numbers from this file are NOT
comparable to the gap-8 tables; the displacement is smaller and everything
scores higher.
"""
import argparse
import csv
import glob
import os

import numpy as np
import torch

import eval_tau as E
from eval_tau import (path, arr, tensor, y_np, np_img, maxy_y, psnr, lapvar,
                      metrics, D)
from baselines_m3svd import build
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def to3(y, dev):
    """RIFE's graph wants 3 channels; give it the same luma three times."""
    t = torch.from_numpy(np.ascontiguousarray(y))[None, None].float().to(dev)
    return t.repeat(1, 3, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-v2.yaml')
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--scenes', default='')
    ap.add_argument('--stride', type=int, default=1,
                    help='take every Nth interior frame (1 = all, the real protocol)')
    ap.add_argument('--max-frames', type=int, default=0,
                    help='stop each clip after this many evaluated frames (0 = all)')
    ap.add_argument('--out', default='results_viz/baselines/p1_frames.csv')
    ap.add_argument('--no-ours', action='store_true')
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()
    bl = {n: build(n, dev) for n in [s for s in args.methods.split(',') if s]}

    scenes = ([s for s in args.scenes.split(',') if s] if args.scenes
              else sorted(os.listdir(os.path.join(D, 'visible_Enhance'))))

    rows = []
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < 4:
            continue
        # files are numbered 1..n; the first and last frame are anchors only,
        # so every i in [2, n-1] has both a = i-1 >= 1 and b = i+1 <= n
        idx = list(range(2, n))[::args.stride]
        if args.max_frames:
            idx = idx[:args.max_frames]
        for i in idx:
            a, b = i - 1, i + 1
            tau = 0.5
            va, vb = tensor(path(s, 'vis', a), dev), tensor(path(s, 'vis', b), dev)
            ia, ib = tensor(path(s, 'ir', a), dev), tensor(path(s, 'ir', b), dev)
            with torch.inference_mode():
                model.arm_flow_selfsup()
                f01, f10, mk, im = model.rife(va, vb, torch.full((1,), tau, device=dev),
                                             return_mask=True, return_image=True)
                mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
                pred = None
                if not args.no_ours:
                    pred = np_img(model(va, ia, vb, ib, scale=(1.0, 1.0), tau=tau))

            vis_gt, ir_gt = arr(path(s, 'vis', i)), arr(path(s, 'ir', i))
            g = maxy_y(vis_gt, ir_gt)
            msk = mag >= float(np.quantile(mag, 0.75))

            if pred is not None:
                r = metrics(y_np(pred), g, msk)
                rows.append(dict(scene=s, i=i, method='ours', protocol='P1', **r))

            # the identity row: what a perfect fusor feeding RIFE would get is
            # not available, but interpolating the *inputs* is: RIFE on the
            # visible pair is the floor this pipeline can be compared against
            r = metrics(y_np(np_img(im)), g, msk)
            rows.append(dict(scene=s, i=i, method='rife(vis)', protocol='P1', **r))

            for name, fn in bl.items():
                try:
                    Fa = fn(y_np(arr(path(s, 'vis', a))), y_np(arr(path(s, 'ir', a))))
                    Fb = fn(y_np(arr(path(s, 'vis', b))), y_np(arr(path(s, 'ir', b))))
                except Exception as exc:                         # noqa: BLE001
                    print('  !! %s %s %d: %s' % (name, s, i, exc))
                    continue
                with torch.inference_mode():
                    _, _, fused_mid = model.rife(
                        to3(Fa, dev), to3(Fb, dev), torch.full((1,), tau, device=dev),
                        return_image=True)
                ys = fused_mid[0, 0].float().cpu().numpy()
                r = metrics(ys, g, msk)
                rows.append(dict(scene=s, i=i, method=name, protocol='P1', **r))
        print('%-10s %d frames' % (s, len(idx)))

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('\nsaved %s (%d rows)' % (args.out, len(rows)))

    order = []
    for r in rows:
        if r['method'] not in order:
            order.append(r['method'])
    print('%-12s %8s %8s %9s %8s %7s' % ('method', 'PSNR', 'SSIM', 'PSNR_mot',
                                         'lap', 'n'))
    for k in order:
        v = [r for r in rows if r['method'] == k]
        print('%-12s %8.3f %8.4f %9.3f %8.5f %7d' % (
            k, np.mean([x['psnr'] for x in v]),
            np.mean([x['ssim'] for x in v]),
            np.mean([x['psnr_m'] for x in v]),
            np.mean([x['lap'] for x in v]), len(v)))


if __name__ == '__main__':
    main()
