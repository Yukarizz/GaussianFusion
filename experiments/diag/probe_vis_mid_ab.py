"""Does RIFE's own visible middle frame beat the decoder's?

vis_mid_from_rife swaps the visible channel of the regression output for the
frame RIFE already synthesized in the same forward pass (zero extra cost).
Crossed with the infrared channel to see the 2x2.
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

CELLS = [(False, 0.0), (False, 1.0), (True, 0.0), (True, 1.0)]
acc = {c: [] for c in CELLS}
vis_q = {}
m.flow_per_modality = True

HDR = ['v%s/i%s' % ('R' if a else 'D', 'mid' if b > 0 else 'aux') for a, b in CELLS]
print('%-11s %4s | %s | %s' % ('clip', 'L',
                               ' '.join('%12s' % h for h in HDR),
                               'visPSNR(dec/rife)'))
for clip, L in wins:
    vf = sorted((VID / clip).glob('*.png'))
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    with torch.inference_mode():
        T = ftgt(g_, ig)
        blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        line = ''
        for c in CELLS:
            m.vis_mid_from_rife, m.ir_mid_warp_blend = c
            y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            p, gh = psnr(y, T), ghost_coef(y, T, blend)
            acc[c].append((p, gh))
            line += ' %6.2f/%5.2f' % (p, gh)
            if c == (True, 1.0):
                vm = m._vis_mid
                if vm.shape[-2:] != g_.shape[-2:]:
                    vm = torch.nn.functional.interpolate(
                        vm, size=g_.shape[-2:], mode='bilinear', align_corners=False)
                vis_q.setdefault('rife', []).append(psnr(vm, g_))
                vis_q.setdefault('dec', []).append(psnr(
                    m._aux_outputs['vis_tau'].clamp(0, 1), g_))
    print('%-11s %4d |%s | %5.2f / %5.2f' % (
        clip, L, line, vis_q['dec'][-1], vis_q['rife'][-1]))

print('-' * 92)
print('MEAN'.ljust(16) + ''.join(
    ' %6.2f/%5.2f' % (sum(p for p, _ in acc[c]) / len(acc[c]),
                      sum(g for _, g in acc[c]) / len(acc[c])) for c in CELLS))
bus = [i for i, (c_, L) in enumerate(wins) if c_ == '1230_1154' and L == 368][0]
print('bus window'.ljust(16) + ''.join(' %6.2f/%5.2f' % acc[c][bus] for c in CELLS))
print('vis channel alone (12-win mean):  decoder %.2f   rife %.2f' % (
    sum(vis_q['dec']) / len(vis_q['dec']), sum(vis_q['rife']) / len(vis_q['rife'])))

Path('save/vis_mid_ab.json').write_text(json.dumps(
    {'cells': [[a, b] for a, b in CELLS],
     'psnr': [[acc[c][i][0] for i in range(len(wins))] for c in CELLS],
     'ghost': [[acc[c][i][1] for i in range(len(wins))] for c in CELLS],
     'wins': wins}, indent=1))
print('wrote save/vis_mid_ab.json')
