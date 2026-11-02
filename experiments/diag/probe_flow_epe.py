"""Is the linear flow extrapolation (f01 * tau) the reason the middle frame cannot
be represented?

Two measurements, both against the true middle frame g:
  A. EPE between 0.5*sp(a,b) and sp(a,g)          -- how wrong the flow itself is
  B. warp error of a with each flow, versus g      -- what that error costs in pixels
Both restricted to pixels where sp(a,g) is forward-backward consistent, so the
reference itself is trustworthy.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1609", 815)]
G = 8


def warp(x, f):
    """Backward warp x by flow f (f points from target to source)."""
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device),
                            torch.arange(w, device=x.device), indexing='ij')
    gx = xx.float()[None] + f[:, 0]
    gy = yy.float()[None] + f[:, 1]
    gx = 2 * gx / max(w - 1, 1) - 1
    gy = 2 * gy / max(h - 1, 1) - 1
    grid = torch.stack([gx, gy], dim=-1)
    return F.grid_sample(x, grid, align_corners=True, padding_mode='border')


def main(cfg_path):
    dev = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev).eval()
    to_t = transforms.ToTensor()
    load = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)

    print('%-11s %7s %7s %8s %8s %8s' %
          ('clip', '|f01|', '|f_gt|', 'EPE lin', 'EPE rel', 'warp L1'))
    print('-' * 56)
    agg = []
    for video, L in SEGS:
        vf = sorted((VID / video).glob('*.png'))
        a, b = load(vf[L]), load(vf[L + G])
        g = load(vf[L + G // 2])
        with torch.inference_mode():
            f_ab = m.spynet(a, b)
            f_ag = m.spynet(a, g)
            f_ga = m.spynet(g, a)
            f_lin = 0.5 * f_ab
            # trust only where sp(a,g) is self-consistent
            cons = (f_ag + warp(f_ga, f_ag)).norm(dim=1, keepdim=True)
            ok = cons < 1.0
            epe = (f_lin - f_ag).norm(dim=1, keepdim=True)
            rel = epe / (f_ag.norm(dim=1, keepdim=True) + 1.0)
            epe_m = float(epe[ok].mean()) if ok.any() else float('nan')
            rel_m = float(rel[ok].mean()) if ok.any() else float('nan')
            w_lin = warp(a, f_lin)
            w_gt = warp(a, f_ag)
            l_lin = float((w_lin - g).abs().mean())
            l_gt = float((w_gt - g).abs().mean())
            n_ok = 100.0 * float(ok.float().mean())
        mag = float(f_ab.norm(dim=1).mean())
        mag_gt = float(f_ag.norm(dim=1).mean())
        print('%-11s %7.2f %7.2f %8.3f %8.3f %8.4f  (faithful px %.1f%%, '
              'warp_gt %.4f)' % (video, mag, mag_gt, epe_m, rel_m, l_lin, n_ok, l_gt),
              flush=True)
        agg.append((epe_m, rel_m, l_lin, l_gt))

    print()
    print('mean EPE(lin vs true) %.3f px, relative %.3f, warp L1 lin %.4f vs true %.4f'
          % tuple(sum(x[i] for x in agg) / len(agg) for i in range(4)))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'configs/train/train-m3svd-reg.yaml')
