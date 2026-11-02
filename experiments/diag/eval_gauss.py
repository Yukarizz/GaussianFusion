"""Score checkpoints on the clean-motion windows, with the Gaussian render as the
output path (OVERFIT_REGRESS_OUT is forced OFF here).

PSNR is printed but is not the judge: on 10 of the 12 windows there is no
resolvable structure, and PSNR there rewards blurring a moving object into its
own ghost. The judge is
  sharp   Laplacian variance of the output / that of the target. <1 means the
          output is softer than the truth, which is what "smeared" looks like.
  ghost   projection of the error on the naive-blend direction, on the 10% of
          pixels where the blend differs most from the target. 1.0 = the naive
          double exposure, 0 = no doubling.
  ssim    structural similarity against the fusion target.
  dPSNR   PSNR minus the blend's PSNR (reference only).
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ['OVERFIT_REGRESS_OUT'] = '0'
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
LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def sharp(x):
    k = LAP.to(x.device, x.dtype).view(1, 1, 3, 3)
    return float(F.conv2d(luma(x), k, padding=1).var()) * 1000.0


def ssim(a, b):
    return float(kornia.metrics.ssim(luma(a), luma(b), window_size=11).mean())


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/train/train-m3svd-gauss.yaml')
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--json', default=None)
    ap.add_argument('--regress', action='store_true',
                    help='score the old maxY regression path instead (reference only)')
    a = ap.parse_args()
    if a.regress:
        os.environ['OVERFIT_REGRESS_OUT'] = '1'

    cfg = yaml.safe_load(open(a.cfg))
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
            bp, bs = psnr(blend, T), sharp(T)
        cases.append((clip, L, a0, ia, b0, ib, T, blend, bp, bs))

    res = {}
    for ck in a.ckpt:
        tag = '%s/%s' % (Path(ck).parent.name, Path(ck).name)
        print('==', tag)
        m = models.make(cfg['model']).to(dev)
        r = m.load_state_dict(load_sd(ck), strict=False)
        if r.missing_keys:
            print('  WARN missing', len(r.missing_keys), r.missing_keys[:2])
        m.eval()
        rows = []
        for clip, L, a0, ia, b0, ib, T, blend, bp, bs in cases:
            with torch.inference_mode():
                y = m(a0, ia, b0, ib, scale=(1.0, 1.0), tau=tau)
                y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
                p = psnr(y, T)
                rows.append(dict(clip=clip, L=L, psnr=p, d=p - bp,
                                 sharp=sharp(y) / max(bs, 1e-9),
                                 ghost=ghost_coef(y, T, blend), ssim=ssim(y, T)))
        for r_ in rows:
            print('  %-11s %4d  PSNR %6.2f  sharp %.2f  ghost %5.3f  ssim %.4f'
                  % (r_['clip'], r_['L'], r_['psnr'], r_['sharp'], r_['ghost'], r_['ssim']))
        agg = {}
        for name, sel in (('ALL12', rows), ('RIGID', [x for x in rows if x['clip'] in RIGID])):
            n = len(sel)
            agg[name] = {k: sum(x[k] for x in sel) / n
                         for k in ('psnr', 'd', 'sharp', 'ghost', 'ssim')}
            print('  %-6s PSNR %6.2f  sharp %.2f  ghost %5.3f  ssim %.4f  dPSNR %+5.2f'
                  % (name, agg[name]['psnr'], agg[name]['sharp'], agg[name]['ghost'],
                     agg[name]['ssim'], agg[name]['d']))
        res[tag] = dict(rows=rows, agg=agg)
        del m
        torch.cuda.empty_cache()

    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
        print('wrote', a.json)


if __name__ == '__main__':
    main()
