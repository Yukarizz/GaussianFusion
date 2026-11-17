"""URT must not move the floor, and must actually span [0,1].

Three checks, all cheap:

  1. step 0 == hard max.  ur_gate is 0 at init, so c = 0 everywhere and the
     routed fusion must reproduce _maxy_fuse bit-exactly.  Measured as
     max|out_routed - out_max| and the PSNR delta on a day and a night clip.

  2. the envelope really collapses at the anchors.  Calling with tau = 0 or
     tau = 1 must produce c = 0 regardless of the head, because there is no
     interpolation error to route at an anchor.

  3. the parameterisation reaches the other side.  With c forced to 1 the
     output must equal min(Yv, Yi) in luma, which the softening form (mcorr)
     provably cannot produce: its weight bottoms out at 0.5.  This is the
     structural difference, verified numerically rather than asserted.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

GF = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GF)
from demo_fusion import load_model  # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def build(cfg_path, dev, ckpt=None):
    m = load_model(ckpt, cfg_path, dev).eval()
    print('   loaded %s' % os.path.basename(ckpt or ''))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--scenes', default='0111_1716,0117_1620')
    args = ap.parse_args()
    dev = 'cuda'

    print('[1] routed(c=0) vs hard max, same weights')
    m = build(args.config, dev, args.ckpt)
    m.unc_route = True
    m.ur_head = torch.nn.Sequential(
        torch.nn.Conv2d(7, 32, 3, padding=1), torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.ReLU(inplace=True),
        torch.nn.Conv2d(32, 1, 3, padding=1)).to(dev)
    torch.nn.init.zeros_(m.ur_head[-1].weight)
    torch.nn.init.zeros_(m.ur_head[-1].bias)
    m.ur_gate = torch.nn.Parameter(torch.zeros(1, device=dev))
    print('   params %.3fM  ur_head %d  gate %.4f'
          % (sum(p.numel() for p in m.parameters()) / 1e6,
             sum(p.numel() for p in m.ur_head.parameters()),
             float(m.ur_gate)))

    for s in args.scenes.split(','):
        v0 = to_t(Image.open(path(s, 'vis', 1)).convert('RGB')).unsqueeze(0).to(dev)
        i0 = to_t(Image.open(path(s, 'ir', 1)).convert('RGB')).unsqueeze(0).to(dev)
        v1 = to_t(Image.open(path(s, 'vis', 9)).convert('RGB')).unsqueeze(0).to(dev)
        i1 = to_t(Image.open(path(s, 'ir', 9)).convert('RGB')).unsqueeze(0).to(dev)
        g = np.maximum(y_np(np.asarray(Image.open(path(s, 'vis', 5)).convert('RGB'),
                                       dtype=np.float32) / 255.0),
                       y_np(np.asarray(Image.open(path(s, 'ir', 5)).convert('RGB'),
                                       dtype=np.float32) / 255.0))
        with torch.inference_mode():
            m.unc_route = False
            m.arm_flow_selfsup()
            o_max = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
            m.unc_route = True
            m.arm_flow_selfsup()
            o_ur = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
            cmean = m._temporal_stats.get('ur_c_mean', float('nan'))
        d = (o_ur - o_max).abs().max().item()
        a = y_np(o_ur[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0))
        b = y_np(o_max[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0))
        print('   %-10s max|d|=%.2e  PSNR routed %.3f  max %.3f  delta %+.3f  c=%.2e'
              % (s, d, psnr(a, g), psnr(b, g), psnr(a, g) - psnr(b, g), cmean))

    print()
    print('[2] the envelope must vanish at the anchors (gate forced to 1)')
    m.ur_gate.data.fill_(1.0)
    with torch.inference_mode():
        m.arm_flow_selfsup()
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=t)
            print('   tau %.2f  max c = %.6f'
                  % (t, m._temporal_stats.get('ur_c_max', float('nan'))))

    print()
    print('[3] can it reach the min?  (softening cannot)')
    v = torch.rand(1, 3, 8, 8, device=dev)
    i = torch.rand(1, 3, 8, 8, device=dev)
    vy = 0.299 * v[:, 0:1] + 0.587 * v[:, 1:2] + 0.114 * v[:, 2:3]
    iy = 0.299 * i[:, 0:1] + 0.587 * i[:, 1:2] + 0.114 * i[:, 2:3]
    for name, c in (('c=0 (max)', 0.0), ('c=0.5', 0.5), ('c=1 (flip)', 1.0)):
        out = m._maxy_fuse_routed(v, i, torch.full((1, 1, 8, 8), c, device=dev))
        oy = 0.299 * out[:, 0:1] + 0.587 * out[:, 1:2] + 0.114 * out[:, 2:3]
        print('   %-12s mean|y - max| %.4f   mean|y - min| %.4f'
              % (name, (oy - torch.max(vy, iy)).abs().mean().item(),
                 (oy - torch.min(vy, iy)).abs().mean().item()))
    oy_m = 0.299 * m._maxy_fuse_corrected(v, i, torch.ones_like(vy))[:, 0:1] \
        + 0.587 * m._maxy_fuse_corrected(v, i, torch.ones_like(vy))[:, 1:2] \
        + 0.114 * m._maxy_fuse_corrected(v, i, torch.ones_like(vy))[:, 2:3]
    print('   mcorr at c=1  mean|y - max| %.4f   mean|y - min| %.4f   (stuck at 0.5)'
          % ((oy_m - torch.max(vy, iy)).abs().mean().item(),
             (oy_m - torch.min(vy, iy)).abs().mean().item()))

    print()
    print('[4] lr grouping')
    hp = [n for n, _ in m.named_parameters() if 'ur_' in n]
    print('   ur params:', hp)


if __name__ == '__main__':
    main()
