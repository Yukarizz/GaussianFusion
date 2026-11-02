"""A/B the per-modality flow on the 12 clean large-motion windows.

Same weights, same router, same tau. The only thing that changes is whether the
infrared branch warps with the visible flow (previous behaviour) or with a flow
estimated from the infrared pair itself.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
sys.path.insert(0, '.')

import kornia
import torch
import torch.nn.functional as F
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


cfg_name = sys.argv[1] if len(sys.argv) > 1 else 'rife'
cfg = yaml.safe_load(open('configs/train/train-m3svd-%s.yaml' % cfg_name))
m = models.make(cfg['model']).to(dev)
r = m.load_state_dict(load_sd('save/run_reg_v1/best.pth'), strict=False)
print('loaded run_reg_v1 weights into', cfg_name, 'config; missing', len(r.missing_keys))
m.eval()

ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(r_['clip'], r_['L']) for r_ in ref['per']]
tau = torch.tensor([TAU], device=dev)

print('%-11s %4s | %7s %7s %7s | %6s %6s %6s'
      % ('clip', 'L', 'psnr_1', 'psnr_2', 'delta', 'gh_1', 'gh_2', 'delta'))
print('-' * 74)

rows = []
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        out = []
        for on in (False, True):
            m.flow_per_modality = on
            y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            out.append((psnr(y, T), ghost_coef(y, T, blend)))
        p1, g1 = out[0]
        p2, g2 = out[1]
    rows.append((clip, L, p1, p2, g1, g2))
    print('%-11s %4d | %7.2f %7.2f %+7.2f | %6.3f %6.3f %+6.3f'
          % (clip, L, p1, p2, p2 - p1, g1, g2, g2 - g1))

n = len(rows)
mp1 = sum(r_[2] for r_ in rows) / n
mp2 = sum(r_[3] for r_ in rows) / n
mg1 = sum(r_[4] for r_ in rows) / n
mg2 = sum(r_[5] for r_ in rows) / n
print('-' * 74)
print('%-11s %4s | %7.2f %7.2f %+7.2f | %6.3f %6.3f %+6.3f'
      % ('MEAN', '', mp1, mp2, mp2 - mp1, mg1, mg2, mg2 - mg1))

rigid = [r_ for r_ in rows if r_[0] == '1230_1154' and r_[1] == 368]
if rigid:
    r_ = rigid[0]
    print('rigid bus window: psnr %.2f -> %.2f   ghost %.3f -> %.3f'
          % (r_[2], r_[3], r_[4], r_[5]))

torch.cuda.synchronize()
t0 = time.time()
with torch.inference_mode():
    for _ in range(5):
        m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
torch.cuda.synchronize()
print('fwd (per-modality on): %.1f ms' % ((time.time() - t0) / 5 * 1000))
m.flow_per_modality = False
torch.cuda.synchronize()
t0 = time.time()
with torch.inference_mode():
    for _ in range(5):
        m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
torch.cuda.synchronize()
print('fwd (per-modality off): %.1f ms' % ((time.time() - t0) / 5 * 1000))

Path('save/ir_flow_ab.json').write_text(json.dumps({
    'cfg': cfg_name, 'mean_psnr_old': mp1, 'mean_psnr_new': mp2,
    'mean_ghost_old': mg1, 'mean_ghost_new': mg2, 'rows': rows}, indent=1))
print('wrote save/ir_flow_ab.json')
