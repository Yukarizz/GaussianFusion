"""Check that turning max_correct on does not move step 0.

A new head is only worth having if it leaves the floor intact: with c ~ 0.05
the delivered frame must still be the max-Y naive fusion to within a few
hundredths of a luma level, and its PSNR must match the hand-built maxY(avg)
candidate.  Anything else and the "+X dB over baseline" claim starts from a
moved floor.

Prints, per pair: PSNR(pred), PSNR(maxY(avg) built here), their difference,
max|pred - maxY| in luma, and the mean gate value c.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
import yaml
from PIL import Image

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
import models                                             # noqa: E402
from models.gaussian_fusion import flow_warp              # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, dev):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def np_img(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def maxy(vis, ir):
    yv, yi = y_np(vis), y_np(ir)
    out = vis.copy()
    out += (np.maximum(yv, yi) - yv)[..., None]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/train/train-m3svd-mcorr.yaml')
    ap.add_argument('--scenes', default='0111_1716,0117_1620')
    ap.add_argument('--gap', type=int, default=8)
    args = ap.parse_args()
    dev = 'cuda'

    cfg = yaml.safe_load(open(args.config))
    model = models.make(cfg['model']).to(dev).eval()
    if cfg.get('res_parabola') and hasattr(model, 'flow_residual_head'):
        model.flow_residual_head.parabolic = True
    model.arm_flow_selfsup()

    print('%-10s %7s %7s %7s %8s %7s %8s' %
          ('scene', 'pred', 'maxYavg', 'delta', 'max|d|', 'gate', '|pred-base|'))
    for s in [x for x in args.scenes.split(',') if x]:
        a0 = 1
        tm, a1 = a0 + args.gap // 2, a0 + args.gap
        tau = (tm - a0) / float(a1 - a0)
        v0, v1 = tensor(path(s, 'vis', a0), dev), tensor(path(s, 'vis', a1), dev)
        i0, i1 = tensor(path(s, 'ir', a0), dev), tensor(path(s, 'ir', a1), dev)
        tt = torch.full((1, 1, 1, 1), tau, device=dev, dtype=v0.dtype)
        with torch.inference_mode():
            model.arm_flow_selfsup()
            pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
            f01, f10, fres = (model._flow_cache[0], model._flow_cache[1],
                              model._flow_cache[2])
            w0 = flow_warp(v0, -(tt * f01 + fres[:, 0:2].to(v0.dtype)))
            wn = flow_warp(v1, -((1 - tt) * f10 + fres[:, 2:4].to(v0.dtype)))
            t1 = torch.full((1,), tau, device=dev)
            if01, if10 = model.rife(i0, i1, t1)
            ia0 = np_img(flow_warp(i0, -tt * if01))
            ia1 = np_img(flow_warp(i1, -((1 - tt) * if10)))
            gate = model._temporal_stats.get('maxcorr_mean', float('nan'))
            ybase = (model._luma(model._warp_base)[0, 0].cpu().numpy())

        ref = maxy(0.5 * (np_img(w0) + np_img(wn)), 0.5 * (ia0 + ia1))
        g = np.maximum(y_np(arr(path(s, 'vis', tm))), y_np(arr(path(s, 'ir', tm))))
        pp = np_img(pred)
        print('%-10s %7.3f %7.3f %+7.3f %8.4f %7.4f %8.4f'
              % (s, psnr(y_np(pp), g), psnr(y_np(ref), g),
                 psnr(y_np(pp), g) - psnr(y_np(ref), g),
                 np.abs(y_np(pp) - y_np(ref)).max(), gate,
                 np.abs(y_np(pp) - ybase).max()))


if __name__ == '__main__':
    main()
