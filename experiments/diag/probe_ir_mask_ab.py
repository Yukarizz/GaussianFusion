"""Grid over how much of the infrared midpoint weighting comes from RIFE's mask.

0.0 = the current 0.5/0.5 average of the two warps
1.0 = weight strictly by RIFE's own blend mask
Both at ir_mid_warp_blend = 1.0, flow_per_modality = True (the current best).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
sys.path.insert(0, '.')

import kornia
import torch
import yaml
from PIL import Image
from torchvision import transforms

import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G, TAU = 8, 0.5


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
    with torch.no_grad():
        e = luma(out) - luma(T)
        d = luma(blend) - luma(T)
        thr = torch.quantile(d.abs().flatten(), 1.0 - frac)
        m = d.abs() >= thr
        return float((e[m] * d[m]).sum() / ((d[m] ** 2).sum() + 1e-12))


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


cfg = yaml.safe_load(open('configs/train/train-m3svd-rife.yaml'))
m = models.make(cfg['model']).to(dev)
r = m.load_state_dict(load_sd('save/run_reg_v1/best.pth'), strict=False)
print('weights: run_reg_v1, missing', len(r.missing_keys))
m.eval()

ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(x['clip'], x['L']) for x in ref['per']]
tau = torch.tensor([TAU], device=dev)

CS = [0.0, 0.25, 0.5, 0.75, 1.0]
acc = {c: [] for c in CS}
m.flow_per_modality, m.ir_mid_warp_blend = True, 1.0

print('%-11s %4s | %s' % ('clip', 'L', ' '.join('%11s' % ('mask%.2f' % c) for c in CS)))
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        line = ''
        for c in CS:
            m.ir_mid_mask_blend = c
            y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            p, gh = psnr(y, T), ghost_coef(y, T, blend)
            acc[c].append((p, gh))
            line += ' %5.2f/%4.2f' % (p, gh)
    print('%-11s %4d |%s' % (clip, L, line))

print('-' * (16 + 12 * len(CS)))
print('MEAN'.ljust(16) + ''.join(
    ' %5.2f/%4.2f' % (sum(p for p, _ in acc[c]) / len(acc[c]),
                      sum(g for _, g in acc[c]) / len(acc[c])) for c in CS))
bus = [i for i, (c_, L) in enumerate(wins) if c_ == '1230_1154' and L == 368][0]
print('bus window'.ljust(16) + ''.join(' %5.2f/%4.2f' % acc[c][bus] for c in CS))
d = [acc[1.0][i][0] - acc[0.0][i][0] for i in range(len(wins))]
print('delta 1.0-0.0: better %d / worse %d / mean %+.3f' % (
    sum(1 for x in d if x > 0.02), sum(1 for x in d if x < -0.02), sum(d) / len(d)))

Path('save/ir_mask_ab.json').write_text(json.dumps(
    {'cs': CS, 'per_c': [[acc[c][i][0] for i in range(len(wins))] for c in CS],
     'ghost': [[acc[c][i][1] for i in range(len(wins))] for c in CS],
     'wins': wins}, indent=1))
print('wrote save/ir_mask_ab.json')
