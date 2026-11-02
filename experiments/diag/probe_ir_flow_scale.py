"""Infrared midpoint: does a full-resolution flow beat the half-res one?

RifeFlow runs at scale=0.5 by default. Infrared is smooth so the half-res flow
upsamples without visible loss on paper, but the warp itself still samples the
full-res infrared through a half-res field. Compare ir_mid built from 0.5 flow
against 1.0 flow, both fused with the same learned visible channel.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, '.')
import kornia
import torch
import yaml
from PIL import Image
from torchvision import transforms
from warp_utils import flow_warp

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


luma = lambda x: kornia.color.rgb_to_grayscale(x)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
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

KEYS = ['ir05(cur)', 'ir10']
acc = {k: [] for k in KEYS}
irq = {k: [] for k in KEYS}
print('%-11s %4s | %s | %s' % ('clip', 'L', ' '.join('%13s' % k for k in KEYS),
                               ' '.join('%8s' % ('ir_' + k) for k in KEYS)))
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
        y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1).clone()
        aux_v = m._aux_outputs['vis_tau'].clamp(0, 1).clone()
        ir05 = m._ir_mid.clone()
        f01, f10 = rf1(ia, ib, tau)
        t = torch.tensor([TAU], device=dev).view(-1, 1, 1, 1)
        ir10 = 0.5 * (flow_warp(ia, -t * f01) + flow_warp(ib, -(1 - t) * f10))
        if ir05.shape[-2:] != ir10.shape[-2:]:
            ir05 = torch.nn.functional.interpolate(
                ir05, size=ir10.shape[-2:], mode='bilinear', align_corners=False)
        blend = ftgt(0.5 * (a + b), 0.5 * (ia + ib))
        outs = {'ir05(cur)': y,
                'ir10': m._maxy_fuse(aux_v, ir10.clamp(0, 1))}
        irs = {'ir05(cur)': ir05.clamp(0, 1), 'ir10': ir10.clamp(0, 1)}
        chk = m._maxy_fuse(aux_v, ir05.clamp(0, 1))
        assert float((chk - y).abs().max()) < 1e-6, 'y != maxy(aux_vis, ir_mid): %.4f' % \
            float((chk - y).abs().max())
    line = ''
    for k in KEYS:
        p, gh = psnr(outs[k], T), ghost_coef(outs[k], T, blend)
        acc[k].append((p, gh))
        irq[k].append(psnr(irs[k], ig))
        line += ' %8.2f/%4.2f' % (p, gh)
    print('%-11s %4d |%s |%s' % (clip, L, line,
                                ''.join('%8.2f' % irq[k][-1] for k in KEYS)))

print('-' * 76)
for k in KEYS:
    print('MEAN %-10s %8.2f/%4.2f    ir channel %.2f' % (
        k, sum(p for p, _ in acc[k]) / len(acc[k]),
        sum(g for _, g in acc[k]) / len(acc[k]), sum(irq[k]) / len(irq[k])))
bus = [i for i, (c_, L) in enumerate(wins) if c_ == '1230_1154' and L == 368][0]
print('BUS  ' + '  '.join('%s %.2f/%.2f ir%.2f' % (k, *acc[k][bus], irq[k][bus])
                          for k in KEYS))
