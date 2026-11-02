"""Score one or more checkpoints on the clean-motion windows.

Two aggregates are printed:
  ALL12   every window in save/clean_motion.json -- 10 of them are defocus /
          smoke with no resolvable structure, PSNR there rewards blur.
  RIGID   only the windows with real rigid motion; this is the number that
          means anything for ghosting.

judge = PSNR vs T, ghost coefficient vs the naive blend, and dPSNR = PSNR - blend.
"""
import argparse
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
RIGID_CLIPS = {'1230_1154'}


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


def build(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    r = m.load_state_dict(load_sd(ckpt), strict=False)
    if r.missing_keys:
        print('  WARN missing', len(r.missing_keys), r.missing_keys[:3])
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/train/train-m3svd-irmid.yaml')
    ap.add_argument('--ckpt', nargs='+', required=True)
    ap.add_argument('--json', default=None)
    a = ap.parse_args()

    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    ref = json.loads(Path('save/clean_motion.json').read_text())
    wins = [(x['clip'], x['L']) for x in ref['per']]
    tau = torch.tensor([TAU], device=dev)

    # judge set is fixed across checkpoints
    cases = []
    for clip, L in wins:
        vf = sorted((VID / clip).glob('*.png'))
        a0, b0 = ld(vf[L]), ld(vf[L + G])
        ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
        g_, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * a0 + 0.5 * b0, 0.5 * ia + 0.5 * ib)
            bp = psnr(blend, T)
        cases.append((clip, L, a0, ia, b0, ib, T, blend, bp))

    res = {}
    for ck in a.ckpt:
        tag = Path(ck).parent.parent.name + '/' + Path(ck).name
        print('==', tag)
        m = build(a.cfg, ck)
        rows = []
        for clip, L, a0, ia, b0, ib, T, blend, bp in cases:
            with torch.inference_mode():
                y = m(a0, ia, b0, ib, scale=(1.0, 1.0), tau=tau)
                y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
                p, gh = psnr(y, T), ghost_coef(y, T, blend)
            rows.append(dict(clip=clip, L=L, psnr=p, ghost=gh, d=p - bp))
            print('  %-11s %4d  %6.2f  ghost %5.3f  dPSNR %+5.2f' % (clip, L, p, gh, p - bp))
        agg = {}
        for name, sel in (('ALL12', rows), ('RIGID', [r for r in rows if r['clip'] in RIGID_CLIPS])):
            n = len(sel)
            agg[name] = dict(psnr=sum(r['psnr'] for r in sel) / n,
                             ghost=sum(r['ghost'] for r in sel) / n,
                             d=sum(r['d'] for r in sel) / n)
            print('  %-6s n=%d  PSNR %6.2f  ghost %5.3f  dPSNR %+5.2f'
                  % (name, n, agg[name]['psnr'], agg[name]['ghost'], agg[name]['d']))
        res[tag] = dict(rows=rows, agg=agg)
        del m
        torch.cuda.empty_cache()

    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
        print('wrote', a.json)


if __name__ == '__main__':
    main()
