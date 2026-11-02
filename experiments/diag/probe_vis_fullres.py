"""Is the visible loss purely the 0.5x working resolution?

RifeFlow defaults to scale=0.5 (half res). Visible frames are sharp, so warping
and upsampling at half res throws away high frequency; infrared is smooth and
survives it. Re-run RIFE for the visible pair at full res and fuse, to see how
much of the 0.3 dB gap to rife_dual that recovers, and what it costs.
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
import yaml
from PIL import Image
from torchvision import transforms

import models
from models.rife_flow import RifeFlow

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
m.load_state_dict(load_sd('save/run_reg_v1/best.pth'), strict=False)
m.eval()
m.flow_per_modality, m.ir_mid_warp_blend = True, 1.0
rf1 = RifeFlow('/home/zeyang/vfi/rife49.onnx', scale=1.0).to(dev).eval()

ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
ref = json.loads(Path('save/clean_motion.json').read_text())
wins = [(x['clip'], x['L']) for x in ref['per']]
tau = torch.tensor([TAU], device=dev)

KEYS = ['cur', 'vis1.0', 'vis1.0+aux']
acc = {k: [] for k in KEYS}
visq = {k: [] for k in KEYS}
tt = {k: 0.0 for k in KEYS}

print('%-11s %4s | %s | %s' % ('clip', 'L',
                               ' '.join('%11s' % k for k in KEYS),
                               ' '.join('%9s' % ('vis_' + k) for k in KEYS)))
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        for k in KEYS:
            m.vis_mid_from_rife = False
        y0 = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
        y0 = (y0[0] if isinstance(y0, tuple) else y0).clamp(0, 1)
        ir_mid = m._ir_mid
        if ir_mid.shape[-2:] != y0.shape[-2:]:
            ir_mid = torch.nn.functional.interpolate(
                ir_mid, size=y0.shape[-2:], mode='bilinear', align_corners=False)
        aux_v = m._aux_outputs['vis_tau'].clamp(0, 1)

        t0 = time.time()
        _, _, vfull = rf1(a, b, tau, return_image=True)
        tt['vis1.0'] += (time.time() - t0) * 1e3
        y1 = m._maxy_fuse(vfull.clamp(0, 1), ir_mid.clamp(0, 1))
        y2 = m._maxy_fuse(0.5 * (vfull.clamp(0, 1) + aux_v), ir_mid.clamp(0, 1))
        outs = {'cur': y0, 'vis1.0': y1.clamp(0, 1), 'vis1.0+aux': y2.clamp(0, 1)}
        vis = {'cur': aux_v, 'vis1.0': vfull.clamp(0, 1),
               'vis1.0+aux': 0.5 * (vfull.clamp(0, 1) + aux_v)}
    line = ''
    for k in KEYS:
        p, gh = psnr(outs[k], T), ghost_coef(outs[k], T, blend)
        acc[k].append((p, gh))
        visq[k].append(psnr(vis[k], g_))
        line += ' %6.2f/%4.2f' % (p, gh)
    print('%-11s %4d |%s |%s' % (clip, L, line,
                                ''.join('%9.2f' % visq[k][-1] for k in KEYS)))

print('-' * 88)
print('MEAN'.ljust(16) + ''.join(
    ' %6.2f/%4.2f' % (sum(p for p, _ in acc[k]) / len(acc[k]),
                      sum(g for _, g in acc[k]) / len(acc[k])) for k in KEYS))
print('vis channel mean'.ljust(16) + ''.join('%9.2f' % (sum(visq[k]) / len(visq[k]))
                                             for k in KEYS))
print('extra cost for full-res visible RIFE: %.0f ms/window' % (tt['vis1.0'] / len(wins)))
