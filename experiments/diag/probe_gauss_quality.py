"""Compare three output routings with fusion-quality metrics instead of PSNR.

  gauss    output = _render_motion_gaussians(...)          pure Gaussian render
  warpavg  output = base + res_head(...)                   warp mean + residual
  regress  output = maxY(aux_vis, ir_mid)                  current 26.80 route

PSNR against the fused target is reported last and only for reference: a fused
image loses information relative to *both* sources, so PSNR against either one
is not a meaningful score. The judge set here is
  ghost    low = no double exposure
  sharp    Laplacian variance, high = crisp texture
  Qabf     gradient information inherited from both sources, high = better
  SCD      correlation of differences, high = better
"""
import argparse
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
    lap = F.conv2d(luma(x), k, padding=1)
    return float(lap.var())


def _grad(x):
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3) / 8.0
    return F.conv2d(x, kx, padding=1), F.conv2d(x, kx.transpose(2, 3), padding=1)


def _q_edge(g_src, a_src, g_fus, a_fus):
    eps = 1e-12
    gs = g_src * g_src + eps
    gf = g_fus * g_fus + eps
    G = torch.where(gs > gf, gf / gs, gs / gf).clamp(0, 1)
    d = (a_src - a_fus).abs()
    d = torch.minimum(d, torch.pi - d)
    A = (1.0 - d / (torch.pi / 2)).clamp(0, 1)
    Qg = 0.9994 / (1.0 + torch.exp(-15.0 * (G - 0.5)))
    Qa = 0.9879 / (1.0 + torch.exp(-22.0 * (A - 0.8)))
    return Qg * Qa


def qabf(A, B, Fu, p=3):
    agx, agy = _grad(luma(A))
    bgx, bgy = _grad(luma(B))
    fgx, fgy = _grad(luma(Fu))
    ag = agx.pow(2) + agy.pow(2)
    bg = bgx.pow(2) + bgy.pow(2)
    fg = fgx.pow(2) + fgy.pow(2)
    aa = torch.atan2(agy, agx)
    ba = torch.atan2(bgy, bgx)
    fa = torch.atan2(fgy, fgx)
    qaf = _q_edge(ag.sqrt(), aa, fg.sqrt(), fa)
    qbf = _q_edge(bg.sqrt(), ba, fg.sqrt(), fa)
    wa, wb = ag.pow(p / 2), bg.pow(p / 2)
    return float((qaf * wa + qbf * wb).sum() / ((wa + wb).sum() + 1e-12))


def _corr(x, y):
    x = x.flatten() - x.mean()
    y = y.flatten() - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-12))


def scd(A, B, Fu):
    return _corr(Fu - B, A - B) + _corr(Fu - A, B - A)


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


def build(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    m.load_state_dict(load_sd(ckpt), strict=False)
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/train/train-m3svd-rife.yaml')
    ap.add_argument('--ckpt', default='save/run_reg_v1/best.pth')
    ap.add_argument('--json', default='save/gauss_quality.json')
    a = ap.parse_args()

    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    ref = json.loads(Path('save/clean_motion.json').read_text())
    wins = [(x['clip'], x['L']) for x in ref['per']]
    tau = torch.tensor([TAU], device=dev)

    cases = []
    for clip, L in wins:
        vf = sorted((VID / clip).glob('*.png'))
        a0, b0 = ld(vf[L]), ld(vf[L + G])
        ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
        g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * a0 + 0.5 * b0, 0.5 * ia + 0.5 * ib)
        cases.append((clip, L, a0, ia, b0, ib, g_, ig, T, blend))

    MODES = [('gauss', False, '0'), ('warpavg', True, '0'), ('regress', True, '1')]

    print('%-8s %6s %7s %6s %6s %6s' % ('mode', 'PSNR*', 'ghost', 'sharp', 'Qabf', 'SCD'))
    out = {}
    for name, warp_res, reg in MODES:
        os.environ['OVERFIT_REGRESS_OUT'] = reg
        m = build(a.cfg, a.ckpt)
        m.warp_residual = warp_res
        rows = []
        for clip, L, a0, ia, b0, ib, g_, ig, T, blend in cases:
            with torch.inference_mode():
                y = m(a0, ia, b0, ib, scale=(1.0, 1.0), tau=tau)
                y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            rows.append(dict(clip=clip, L=L, psnr=psnr(y, T),
                             ghost=ghost_coef(y, T, blend), sharp=sharp(y),
                             qabf=qabf(g_, ig, y), scd=scd(g_, ig, y)))
        for tag, sel in (('ALL12', rows), ('RIGID', [r for r in rows if r['clip'] in RIGID])):
            n = len(sel)
            agg = dict(psnr=sum(r['psnr'] for r in sel) / n,
                       ghost=sum(r['ghost'] for r in sel) / n,
                       sharp=sum(r['sharp'] for r in sel) / n,
                       qabf=sum(r['qabf'] for r in sel) / n,
                       scd=sum(r['scd'] for r in sel) / n)
            print('%-8s %6.2f %7.3f %6.1f %6.3f %6.3f   [%s n=%d]'
                  % (name, agg['psnr'], agg['ghost'], agg['sharp'], agg['qabf'], agg['scd'], tag, n))
            out['%s/%s' % (name, tag)] = agg
        out[name + '/rows'] = rows
        del m
        torch.cuda.empty_cache()

    Path(a.json).write_text(json.dumps(out, indent=1))
    print('wrote', a.json)


if __name__ == '__main__':
    main()
