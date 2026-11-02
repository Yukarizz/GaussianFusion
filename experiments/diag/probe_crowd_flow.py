"""1207_1712 is not a 41 px motion clip.  Verify it three ways.

1. raw frame differences: a vs g, g vs b, a vs b
2. what the model produces if the flow is replaced by the trustworthy one
   (a->g scaled by 2, i.e. the displacement a->b implied by the half-interval flow)
3. a flow-magnitude histogram of the spynet output, split by region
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
G = 8


def warp(x, f):
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device),
                            torch.arange(w, device=x.device), indexing='ij')
    gx = xx.float()[None] + f[:, 0]
    gy = yy.float()[None] + f[:, 1]
    return F.grid_sample(x, torch.stack([2 * gx / (w - 1) - 1, 2 * gy / (h - 1) - 1], -1),
                         align_corners=True, padding_mode='border')


def main(cfg_path):
    dev = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev).eval()
    to_t = transforms.ToTensor()
    load = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    for video, L in [("1207_1712", 450), ("0115_1834", 225)]:
        vf = sorted((VID / video).glob('*.png'))
        a, b = load(vf[L]), load(vf[L + G])
        g = load(vf[L + G // 2])
        with torch.inference_mode():
            f_ab = m.spynet(a, b)
            f_ag = m.spynet(a, g)
            # the flow a->b implied by the half-interval measurement
            f_ab_hat = 2.0 * f_ag
            w_ab = warp(a, 0.5 * f_ab)
            w_hat = warp(a, 0.5 * f_ab_hat)
            w_none = a
        print('=== %s ===' % video)
        print('  |a-g| L1 %.4f   |g-b| L1 %.4f   |a-b| L1 %.4f'
              % (float((a - g).abs().mean()), float((g - b).abs().mean()),
                 float((a - b).abs().mean())))
        print('  mean |f_ab| %.2f px   mean |2*f_ag| %.2f px' %
              (float(f_ab.norm(dim=1).mean()), float(f_ab_hat.norm(dim=1).mean())))
        for tag, w in (('no warp (a itself)', w_none),
                       ('warp by 0.5*f_ab (spynet)', w_ab),
                       ('warp by 0.5*2*f_ag', w_hat)):
            print('  %-26s -> g  L1 %.4f' % (tag, float((w - g).abs().mean())))
        print()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'configs/train/train-m3svd-reg.yaml')
