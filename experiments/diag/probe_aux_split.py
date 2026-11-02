"""Decompose the regression output: which branch destroys the detail?

new output = maxY(aux_vis, aux_ir).  aux_vis was verified visually sharp earlier,
so the suspect is aux_ir.  Report per-image fidelity AND a plain high-frequency
energy (Laplacian variance) so "sharpness" is a number, not an impression.
"""
import sys
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
import kornia
import lpips as lpips_lib
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

os.environ['OVERFIT_REGRESS_OUT'] = '1'

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1609", 815)]
G = 8


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def hf(x):
    """Laplacian variance: mean of squared 3x3 Laplacian, in 0..1 units."""
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    l = F.conv2d(x, k, padding=1, groups=3)
    return float((l ** 2).mean()) * 1e4


def main(ckpt, cfg_path):
    dev = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    LP = lpips_lib.LPIPS(net='alex').to(dev).eval()
    to_t = transforms.ToTensor()
    load = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)

    keys = ['T', 'visGT', 'irGT', 'aux_vis', 'aux_ir', 'new', 'blend']
    rows = {k: [] for k in keys}
    print('%-11s %-10s %8s %8s %8s' % ('clip', 'branch', '->T dB', 'LPIPS', 'HF*1e4'))
    print('-' * 50)
    for video, L in SEGS:
        vf = sorted((VID / video).glob('*.png'))
        a, b = load(vf[L]), load(vf[L + G])
        ia, ib = load(IRDIR / video / vf[L].name), load(IRDIR / video / vf[L + G].name)
        g = load(vf[L + G // 2])
        ig = load(IRDIR / video / vf[L + G // 2].name)
        tau = torch.tensor([0.5], device=dev)
        with torch.inference_mode():
            out = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            if isinstance(out, tuple):
                out = out[0]
            aux = m._aux_outputs
            av = aux.get('vis_tau').clamp(0, 1)
            ai = aux.get('ir_tau').clamp(0, 1)
            T = ftgt(g, ig)
            cand = {'T': T, 'visGT': g, 'irGT': ig, 'aux_vis': av, 'aux_ir': ai,
                    'new': out.clamp(0, 1), 'blend': ftgt(0.5 * a + 0.5 * b,
                                                          0.5 * ia + 0.5 * ib)}
            for k, x in cand.items():
                if k == 'visGT':
                    continue
                ps = float(-10 * torch.log10(((x - T) ** 2).mean() + 1e-12))
                lp = float(LP(x * 2 - 1, T * 2 - 1).item())
                rows[k].append((ps, lp, hf(x)))
                print('%-11s %-10s %8.2f %8.4f %8.2f'
                      % (video, k, ps, lp, hf(x)), flush=True)
        print()

    print('%-10s %8s %8s %8s' % ('branch', '->T dB', 'LPIPS', 'HF*1e4'))
    print('-' * 40)
    for k in keys:
        if not rows[k]:
            continue
        p = sum(r[0] for r in rows[k]) / len(rows[k])
        l = sum(r[1] for r in rows[k]) / len(rows[k])
        h = sum(r[2] for r in rows[k]) / len(rows[k])
        print('%-10s %8.2f %8.4f %8.2f' % (k, p, l, h))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
