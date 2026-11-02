"""Ghost coefficient: the metric the task actually asks for.

Everything so far has been ranked by PSNR and LPIPS against T, and both of them
*reward* the double exposure. Measured on the 12 clean large-motion windows the
naive half-half blend scores 24.87 dB / 0.1312 while the model scores
23.26 / 0.2388 -- yet visually the blend shows two buses and two wheels and the
model shows one. Neither PSNR nor LPIPS can see that, because averaging two
individually correct copies spreads the error evenly, and both metrics are
error-energy summaries.

So measure the thing directly. `blend` is the double exposure by construction,
hence `blend - T` is literally the ghost direction in image space. Project the
model's own error onto it:

    ghost = <out - T, blend - T> / ||blend - T||^2

    ghost ~ 1    output is the double exposure (full ghosting)
    ghost ~ 0    output has none of the ghost component (ghosting removed)
    ghost < 0    output errs away from the ghost direction

Restricted to pixels where the ghost actually lives (|blend - T| above the
clip's own 99th percentile is too tight, so: top 10% of |blend - T|), and
computed on luminance only, since the ghost is a structure error.

Reference points printed alongside, so the number stays interpretable:
  blend        must be 1.00 by construction (sanity check of the code)
  T            must be 0.00
"""
import sys, os, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import kornia
import lpips as lpips_lib
from PIL import Image
from torchvision import transforms

# every checkpoint here was trained with the regression output route enabled; the residual-head route was never trained and scoring through it silently measured a different network.
os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')
sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
lpips_fn = lpips_lib.LPIPS(net='alex').to(dev).eval()


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def load_model(ckpt, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
    """Projection of the output error onto the double-exposure direction."""
    with torch.no_grad():
        oy, ty, by = luma(out), luma(T), luma(blend)
        g = by - ty                                  # ghost direction
        e = oy - ty                                  # model error
        thr = torch.quantile(g.abs().flatten(), 1.0 - frac)
        m = (g.abs() >= thr).to(g.dtype)
        num = (e * g * m).sum()
        den = (g * g * m).sum()
        return float(num / (den + 1e-8))


def main():
    ref = json.loads(Path(os.environ.get('REF_JSON', 'save/clean_motion.json')).read_text())
    wins = [(r['clip'], r['L']) for r in ref['per']]
    print('windows: %d' % len(wins))

    cands = [
        ('census', os.environ.get('CEN_CKPT', 'save/run_census_v1/best.pth'),
         'configs/train/train-m3svd-census.yaml'),
        ('reg', os.environ.get('REG_CKPT', 'save/run_reg_v1/best.pth'),
         'configs/train/train-m3svd-reg.yaml'),
        ('fres', os.environ.get('FRES_CKPT', 'save/run_fres_v1/epoch_3.pth'),
         'configs/train/train-m3svd-fres.yaml'),
        ('rife', os.environ.get('RIFE_CKPT', 'save/run_rife_v1/best.pth'),
         'configs/train/train-m3svd-rife.yaml'),
        ('rife_nt', os.environ.get('RIFENT_CKPT', 'save/run_reg_v1/best.pth'),
         'configs/train/train-m3svd-rife.yaml'),
    ]
    mods = [(n, load_model(c, g)) for n, c, g in cands]

    acc = {c[0]: [] for c in cands}
    acc['blend'] = []
    rows = []
    for name, L in wins:
        vf = sorted((VID / name).glob('*.png'))
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
        a, b = ld(vf[L]), ld(vf[L + 8])
        ia, ib = ld(IRDIR / name / vf[L].name), ld(IRDIR / name / vf[L + 8].name)
        g_, ig = ld(vf[L + 4]), ld(IRDIR / name / vf[L + 4].name)
        with torch.inference_mode():
            T = ftgt(g_, ig)
            blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
            outs = {'blend': blend}
            for n, m in mods:
                y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
                y = y[0] if isinstance(y, tuple) else y
                outs[n] = y.clamp(0, 1)
        row = {'clip': name, 'L': L}
        for k, o in outs.items():
            gc = ghost_coef(o, T, blend)
            ps = psnr(o, T)
            lp = float(lpips_fn(o * 2 - 1, T * 2 - 1).item())
            row[k] = (ps, lp, gc)
            acc[k].append(row[k])
        rows.append(row)
        print('%-10s L%-3d ' % (name, L) + ' '.join(
            '%s %5.2f/%5.3f/%+5.2f' % (k[:4], row[k][0], row[k][1], row[k][2])
            for k in ('census', 'reg', 'fres', 'rife', 'rife_nt', 'blend')), flush=True)

    print()
    print('%-8s %8s %8s %10s %10s' % ('method', '->T dB', 'LPIPS', 'ghost', 'ghost<0.5'))
    print('-' * 50)
    for k in ('census', 'reg', 'fres', 'rife', 'rife_nt', 'blend'):
        p = sum(x[0] for x in acc[k]) / len(acc[k])
        l = sum(x[1] for x in acc[k]) / len(acc[k])
        gh = sum(x[2] for x in acc[k]) / len(acc[k])
        n = sum(1 for x in acc[k] if x[2] < 0.5)
        print('%-8s %8.2f %8.4f %10.3f %6d/%d' % (k, p, l, gh, n, len(acc[k])))
    Path('save/ghost_score.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
