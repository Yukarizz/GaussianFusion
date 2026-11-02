"""Find windows that are both clean (no exposure jump) and genuinely large-motion,
then score model vs no-interpolation on them.

Motion is accepted only if the half-interval flow agrees with the full-interval flow
(|f_ab| ~ 2*|f_ag|) and the two halves change symmetrically (d(a,g) ~ d(g,b)).
Both guards exist because spynet can invent a global translation from a photometric
change, which is exactly what produced the false "41 px" segment.
"""
import sys, json, os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
import kornia
import lpips as lpips_lib
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
G = 8
MAX_PER_VID = 24
MIN_FLOW = 6.0


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def hf(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    return float((torch.nn.functional.conv2d(x, k, padding=1, groups=3) ** 2).mean()) * 1e4


def warp(x, f):
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device),
                            torch.arange(w, device=x.device), indexing='ij')
    gx = xx.float()[None] + f[:, 0]
    gy = yy.float()[None] + f[:, 1]
    return F.grid_sample(x, torch.stack([2 * gx / (w - 1) - 1, 2 * gy / (h - 1) - 1], -1),
                         align_corners=True, padding_mode='border')


def load_model(ckpt, cfg_path, dev):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


def main():
    dev = 'cuda'
    rep = json.loads(Path('save/jump_report.json').read_text())
    import os
    new = load_model(os.environ.get('NEW_CKPT', 'save/run_reg_v1/epoch_2.pth'),
                     os.environ.get('NEW_CFG', 'configs/train/train-m3svd-reg.yaml'), dev)
    old = load_model(os.environ.get('OLD_CKPT', 'save/run_fres_v1/epoch_3.pth'),
                     os.environ.get('OLD_CFG', 'configs/train/train-m3svd-fres.yaml'), dev)
    LP = lpips_lib.LPIPS(net='alex').to(dev).eval()
    to_t = transforms.ToTensor()
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    tau = torch.tensor([0.5], device=dev)

    cands = []
    for name, d in rep.items():
        vd = VID / name
        if not vd.is_dir():
            continue
        vf = sorted(vd.glob('*.png'))
        bad = set()
        for L in d['bad_windows']:
            bad.update(range(max(L - G, 0), L + G + 1))
        starts = [L for L in range(0, len(vf) - G, 16) if L not in bad]
        for L in starts[:MAX_PER_VID]:
            a, b = ld(vf[L]), ld(vf[L + G])
            g = ld(vf[L + G // 2])
            with torch.inference_mode():
                f_ab = new.spynet(a, b)
                f_ag = new.spynet(a, g)
            m_ab = float(f_ab.norm(dim=1).mean())
            m_ag = float(f_ag.norm(dim=1).mean())
            if m_ab < MIN_FLOW:
                continue
            # flow must actually improve the warp, else it is a hallucination
            with torch.inference_mode():
                gain = (float((a - g).abs().mean())
                        - float((warp(a, -0.5 * f_ab) - g).abs().mean()))
            if gain <= 0:
                continue
            ratio = abs(m_ab - 2 * m_ag) / max(m_ab, 1e-6)
            d_ag = float((a - g).abs().mean())
            d_gb = float((g - b).abs().mean())
            sym = d_ag / max(d_gb, 1e-6)
            if ratio > 0.35 or not (0.5 <= sym <= 2.0):
                continue
            cands.append((name, L, m_ab, m_ag, ratio, d_ag, d_gb, gain))

    cands.sort(key=lambda r: -r[2])
    print('clean large-motion windows: %d (from %d videos)'
          % (len(cands), len(set(c[0] for c in cands))))
    print('%-11s %5s %7s %7s %7s %8s %8s %8s' %
          ('clip', 'L', '|f01|', '|f_ag|', 'ratio', 'd(a,g)', 'd(g,b)', 'warpgain'))
    print('-' * 70)
    for c in cands[:12]:
        print('%-11s %5d %7.2f %7.2f %7.3f %8.4f %8.4f %+8.4f' % c)
    print()

    acc = {k: [] for k in ('new', 'old', 'blend')}
    per = []
    for name, L, m_ab, *_ in cands[:12]:
        vf = sorted((VID / name).glob('*.png'))
        a, b = ld(vf[L]), ld(vf[L + G])
        ia, ib = ld(IRDIR / name / vf[L].name), ld(IRDIR / name / vf[L + G].name)
        g, ig = ld(vf[L + G // 2]), ld(IRDIR / name / vf[L + G // 2].name)
        with torch.inference_mode():
            yn = new(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            yn = yn[0] if isinstance(yn, tuple) else yn
            yo = old(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            yo = yo[0] if isinstance(yo, tuple) else yo
            yb = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
            T = ftgt(g, ig)
        row = {'clip': name, 'L': L, 'flow': m_ab}
        for k, x in (('new', yn.clamp(0, 1)), ('old', yo.clamp(0, 1)), ('blend', yb)):
            ps = float(-10 * torch.log10(((x - T) ** 2).mean() + 1e-12))
            lp = float(LP(x * 2 - 1, T * 2 - 1).item())
            acc[k].append((ps, lp, hf(x)))
            row[k] = (ps, lp, hf(x))
        per.append(row)
        print('%-11s L%-5d flow%5.1f  new %5.2f/%.3f/%4.0f  old %5.2f/%.3f/%4.0f  '
              'blend %5.2f/%.3f/%4.0f'
              % (name, L, m_ab, row['new'][0], row['new'][1], row['new'][2],
                 row['old'][0], row['old'][1], row['old'][2],
                 row['blend'][0], row['blend'][1], row['blend'][2]), flush=True)

    print()
    print('%-10s %8s %8s %7s %10s' % ('method', '->T dB', 'LPIPS', 'HF', 'wins/blend'))
    print('-' * 48)
    for k in ('new', 'old', 'blend'):
        p = sum(x[0] for x in acc[k]) / len(acc[k])
        l = sum(x[1] for x in acc[k]) / len(acc[k])
        h = sum(x[2] for x in acc[k]) / len(acc[k])
        w = sum(1 for r in per if r[k][0] > r['blend'][0])
        print('%-10s %8.2f %8.4f %7.1f %6d/%d' % (k, p, l, h, w, len(per)))
    Path(os.environ.get('OUT_JSON', 'save/clean_motion.json')).write_text(json.dumps(
        {'cands': cands, 'per': [{'clip': r['clip'], 'L': r['L'],
                                  'new': r['new'], 'old': r['old'],
                                  'blend': r['blend']} for r in per]}, indent=1))


if __name__ == '__main__':
    main()
