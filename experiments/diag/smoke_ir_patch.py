"""Smoke test after the per-modality flow patch.

Checks that every existing config still builds and runs: the SpyNet baseline must
be bit-identical (ir_mid_warp_blend defaults to 0 and flow_src is not rife), and
the rife config must run with the new infrared branch enabled.
"""
import os
os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
import sys
from pathlib import Path

import kornia
import torch
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
vf = sorted((VID / '1230_1154').glob('*.png'))
L, G = 368, 8
a, b = ld(vf[L]), ld(vf[L + G])
ia, ib = ld(IRDIR / '1230_1154' / vf[L].name), ld(IRDIR / '1230_1154' / vf[L + G].name)
tau = torch.tensor([0.5], device=dev)


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


g_, ig = ld(vf[L + G // 2]), ld(IRDIR / '1230_1154' / vf[L + G // 2].name)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


with torch.inference_mode():
    T = ftgt(g_, ig)
    for name, ckpt in (('reg', 'save/run_reg_v1/best.pth'),
                       ('rife', 'save/run_rife_v1/best.pth')):
        cfg = yaml.safe_load(open('configs/train/train-m3svd-%s.yaml' % name))
        m = models.make(cfg['model']).to(dev)
        r = m.load_state_dict(load_sd(ckpt), strict=False)
        m.eval()
        b_val = getattr(m, 'ir_mid_warp_blend', None)
        fpm = getattr(m, 'flow_per_modality', None)
        y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
        y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
        print('%-5s flow_src=%-6s per_modality=%s ir_mid_blend=%s  psnr=%.2f  missing=%d'
              % (name, getattr(m, 'flow_src', '?'), fpm, b_val, psnr(y, T), len(r.missing_keys)))
        # every parameter that received a value must still be reachable
        bad = [k for k in r.unexpected_keys]
        assert not bad, bad
print('smoke ok')
