"""Is the forward-backward check telling the truth on real clips?

Three questions, in the order that decides whether the mechanism is worth a run:

  1. what does the cycle error actually look like (percentiles, not means)?
  2. where the cycle does NOT close, is the RIFE target still a useful
     displacement -- i.e. does warping the output by that target still reduce
     the error against the true middle frame?  If it does not, masking the
     supervision there is right; if it does, masking throws away the pixels
     that needed the head most.
  3. how much of the weighted mass survives at a given sigma.

The bins are by confidence, so the answer to (2) is reported per confidence
band together with the share of the total error each band carries -- a band can
look good and be irrelevant, or look bad and hold everything.
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, '.')
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from models.gaussian_fusion import flow_warp

GF = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-fbcons.yaml')
    ap.add_argument('--scenes', type=int, default=12)
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--gap', type=int, default=8)
    args = ap.parse_args()

    dev = 'cuda'
    model = load_model(args.ckpt, args.config, dev).eval()
    model.arm_flow_selfsup()
    scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))[:args.scenes]

    A = {k: [] for k in ('err_vis', 'err_ir', 'conf', 'route', 'e0', 'e1',
                         'tgt', 'occl_vis', 'occl_ir')}
    for s in scenes:
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < args.gap + 2:
            continue
        room = n - args.gap - 1
        starts = [1 + int(round(k * room / max(args.pairs, 1)))
                  for k in range(args.pairs)]
        for a0 in sorted(set(min(a, n - args.gap - 1) for a in starts)):
            a1, tm = a0 + args.gap, a0 + args.gap // 2
            tau = (tm - a0) / float(a1 - a0)
            v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
            i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
            with torch.inference_mode():
                model.arm_flow_selfsup()
                out = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
                fb = model._fb
                pre = model._pre_refine.float()
                vis_gt = torch.from_numpy(arr(path(s, 'vis', tm))).permute(2, 0, 1)
                ir_gt = torch.from_numpy(arr(path(s, 'ir', tm))).permute(2, 0, 1)
                vis_gt = vis_gt[None].to(dev)
                ir_gt = ir_gt[None].to(dev)
                gy = torch.maximum(y_t(vis_gt), y_t(ir_gt))
                py = y_t(pre)
                # the target the head is actually supervised with
                p3 = py.repeat(1, 3, 1, 1).clamp(0, 1)
                g3 = gy.repeat(1, 3, 1, 1).clamp(0, 1)
                t05 = torch.full((1,), 0.5, device=dev)
                f01, _ = model.rife(p3, g3, t05)
                e0 = (py - gy).abs()
                e1 = (y_t(flow_warp(pre, -f01.float())) - gy).abs()
            A['err_vis'].append(fb['err_vis'].reshape(-1).cpu().numpy())
            A['err_ir'].append(fb['err_ir'].reshape(-1).cpu().numpy())
            A['conf'].append(fb['conf'].reshape(-1).cpu().numpy())
            A['route'].append(fb['route'].reshape(-1).cpu().numpy())
            A['occl_vis'].append(fb['occl_vis'].reshape(-1).cpu().numpy())
            A['occl_ir'].append(fb['occl_ir'].reshape(-1).cpu().numpy())
            A['e0'].append(e0.reshape(-1).cpu().numpy())
            A['e1'].append(e1.reshape(-1).cpu().numpy())
            A['tgt'].append(f01.norm(dim=1, keepdim=True).reshape(-1).cpu().numpy())
            print('  %-14s a0=%3d  conf=%.3f  err_v=%.2f  err_i=%.2f'
                  % (s, a0, float(fb['conf'].mean()), float(fb['err_vis'].mean()),
                     float(fb['err_ir'].mean())))

    A = {k: np.concatenate(v) for k, v in A.items()}
    print('\n=== 1. cycle error, px (per pixel, %d pairs) ===' % len(A['err_vis']))
    for k, name in (('err_vis', 'visible pair'), ('err_ir', 'infrared pair')):
        q = np.percentile(A[k], [10, 50, 75, 90, 99])
        print('  %-13s p10=%.2f p50=%.2f p75=%.2f p90=%.2f p99=%.2f'
              % (name, q[0], q[1], q[2], q[3], q[4]))
    print('  occluded (err > 1 px): vis %.1f%%  ir %.1f%%'
          % (100 * A['occl_vis'].mean(), 100 * A['occl_ir'].mean()))
    print('  route (share of pixel given to visible): mean %.3f' % A['route'].mean())

    print('\n=== 2. is the target still useful where the cycle fails? ===')
    print('  bin by conf   pixels%   err_mass%   e0      e1      gain    tgt px')
    qs = np.quantile(A['conf'], [0.25, 0.5, 0.75])
    edges = np.array([0.0] + list(qs) + [1.01])
    for i in range(4):
        m = (A['conf'] >= edges[i]) & (A['conf'] < edges[i + 1])
        if m.sum() == 0:
            continue
        print('  conf %.2f-%.2f  %6.1f%%   %6.1f%%     %.4f  %.4f  %+.4f  %.2f'
              % (edges[i], edges[i + 1], 100 * m.mean(),
                 100 * A['e0'][m].sum() / A['e0'].sum(),
                 A['e0'][m].mean(), A['e1'][m].mean(),
                 A['e1'][m].mean() - A['e0'][m].mean(), A['tgt'][m].mean()))

    print('\n=== 3. weighting under different sigma ===')
    print('  sigma   conf_mean   frac(conf<0.2)   err_mass_kept   mean_gain')
    for sg in (0.5, 1.0, 2.0, 4.0, 8.0):
        ev = np.exp(-A['err_vis'] / sg).clip(0.05, 1.0)
        ei = np.exp(-A['err_ir'] / sg).clip(0.05, 1.0)
        c = np.maximum(ev, ei)
        kept = float((c * A['e0']).sum() / A['e0'].sum())
        gain = float(((c * (A['e0'] - A['e1'])).sum() / c.sum()))
        print('  %5.1f   %8.3f   %12.1f%%   %12.1f%%   %+10.4f'
              % (sg, c.mean(), 100 * (c < 0.2).mean(), 100 * kept, gain))

    print('\n=== 4. correlation conf vs per-pixel error ===')
    idx = np.random.default_rng(0).choice(A['conf'].size, 200000, replace=False)
    cc = np.corrcoef(A['conf'][idx], A['e0'][idx])[0, 1]
    print('  corr(conf, |out_pre - GT|) = %+.3f' % cc)
    print('  corr(conf, |target|)       = %+.3f'
          % np.corrcoef(A['conf'][idx], A['tgt'][idx])[0, 1])


if __name__ == '__main__':
    main()
