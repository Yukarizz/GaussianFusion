"""Recombine the Gaussian render with the residual head in several ways.

res = (base + res) - base, so the existing residual can be re-anchored on the
Gaussian render without retraining. Metrics: ghost / sharpness / Qabf / SCD;
PSNR is printed last and is only a sanity check.
"""
import json
import os
import sys
from pathlib import Path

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
RIGID = {'1230_1154'}


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
    e = luma(out) - luma(T)
    d = luma(blend) - luma(T)
    thr = torch.quantile(d.abs().flatten(), 1.0 - frac)
    m = d.abs() >= thr
    return float((e[m] * d[m]).sum() / ((d[m] ** 2).sum() + 1e-12))


def sharp(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return float(F.conv2d(luma(x), k, padding=1).var()) * 1000.0


def _grad(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 8.0
    return F.conv2d(x, kx, padding=1), F.conv2d(x, kx.transpose(2, 3), padding=1)


def _q_edge(gs, asrc, gf, afus):
    eps = 1e-12
    G = torch.where(gs * gs > gf * gf, gf * gf / (gs * gs + eps), gs * gs / (gf * gf + eps)).clamp(0, 1)
    d = (asrc - afus).abs()
    d = torch.minimum(d, torch.pi - d)
    A = (1.0 - d / (torch.pi / 2)).clamp(0, 1)
    return (0.9994 / (1.0 + torch.exp(-15.0 * (G - 0.5)))) * (0.9879 / (1.0 + torch.exp(-22.0 * (A - 0.8))))


def qabf(A, B, Fu, p=3):
    agx, agy = _grad(luma(A))
    bgx, bgy = _grad(luma(B))
    fgx, fgy = _grad(luma(Fu))
    ag, bg, fg = agx.pow(2) + agy.pow(2), bgx.pow(2) + bgy.pow(2), fgx.pow(2) + fgy.pow(2)
    fa = torch.atan2(fgy, fgx)
    qaf = _q_edge(ag.sqrt(), torch.atan2(agy, agx), fg.sqrt(), fa)
    qbf = _q_edge(bg.sqrt(), torch.atan2(bgy, bgx), fg.sqrt(), fa)
    wa, wb = ag.pow(p / 2), bg.pow(p / 2)
    return float((qaf * wa + qbf * wb).sum() / ((wa + wb).sum() + 1e-12))


def _corr(x, y):
    x = x.flatten() - x.mean()
    y = y.flatten() - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))


def scd(A, B, Fu):
    return _corr(Fu - B, A - B) + _corr(Fu - A, B - A)


def maxy(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def main():
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    ref = json.loads(Path('save/clean_motion.json').read_text())
    wins = [(x['clip'], x['L']) for x in ref['per']]
    tau = torch.tensor([TAU], device=dev)

    os.environ['OVERFIT_REGRESS_OUT'] = '0'
    cfg = yaml.safe_load(open('configs/train/train-m3svd-rife.yaml'))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load('save/run_reg_v1/best.pth', map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=False)
    m.eval()
    m.warp_residual = True

    print('%-16s %6s %7s %6s %6s %6s' % ('variant', 'PSNR*', 'ghost', 'sharp', 'Qabf', 'SCD'))
    agg = {}
    for clip, L in wins:
        vf = sorted((VID / clip).glob('*.png'))
        a0, b0 = ld(vf[L]), ld(vf[L + G])
        ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
        g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * a0 + 0.5 * b0, 0.5 * ia + 0.5 * ib)
            y = m(a0, ia, b0, ib, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1).clone()
            gs = m._gauss_raw.clamp(0, 1).clone()
            bs = m._warp_base.clamp(0, 1).clone()
            irm = m._ir_mid.clamp(0, 1).clone()
            res = (y - bs).clone()
            var = {
                'base+res': y,
                'gauss+res': (gs + res).clamp(0, 1),
                'gauss': gs,
                'gauss+0.5res': (gs + 0.5 * res).clamp(0, 1),
                'gauss+res maxY ir': maxy((gs + res).clamp(0, 1), irm),
                'gauss maxY ir': maxy(gs, irm),
            }
        for k, v in var.items():
            d = agg.setdefault(k, dict(psnr=0., ghost=0., sharp=0., qabf=0., scd=0., rigid=[]))
            d['psnr'] += psnr(v, T)
            d['ghost'] += ghost_coef(v, T, blend)
            d['sharp'] += sharp(v)
            d['qabf'] += qabf(g_, ig, v)
            d['scd'] += scd(g_, ig, v)
            if clip in RIGID:
                d['rigid'].append((psnr(v, T), ghost_coef(v, T, blend), qabf(g_, ig, v), sharp(v)))
        if clip == '1230_1154' and L == 368:
            for k, v in var.items():
                Image.fromarray((v[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save(
                    'save/gq_%s.png' % k.replace(' ', '_'))
            Image.fromarray((g_[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save('save/gq_gtvis.png')
            Image.fromarray((T[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save('save/gq_gtT.png')

    n = len(wins)
    for k, d in agg.items():
        r = d['rigid']
        print('%-16s %6.2f %7.3f %6.1f %6.3f %6.3f   | RIGID psnr %.2f ghost %.3f qabf %.3f sharp %.1f'
              % (k, d['psnr'] / n, d['ghost'] / n, d['sharp'] / n, d['qabf'] / n, d['scd'] / n,
                 sum(x[0] for x in r) / len(r), sum(x[1] for x in r) / len(r),
                 sum(x[2] for x in r) / len(r), sum(x[3] for x in r) / len(r)))

    Path('save/gauss_recombine.json').write_text(json.dumps(
        {k: {kk: (vv if kk != 'rigid' else vv) for kk, vv in v.items()} for k, v in agg.items()}, indent=1))


if __name__ == '__main__':
    main()
