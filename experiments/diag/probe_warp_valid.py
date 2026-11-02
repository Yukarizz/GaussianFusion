"""Does warping actually help?  The only self-contained test of a flow field.

A flow is useful iff moving the anchor along it lands closer to the middle frame:
    gain = L1(a, g) - L1(warp(a, 0.5*f01), g)   > 0
No ground truth needed.  Bucket by |f01| to see where flow stops paying off.
"""
import sys, json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
G = 8
BUCKETS = [(0, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 200)]


def warp(x, f):
    b, _, h, w = x.shape
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device),
                            torch.arange(w, device=x.device), indexing='ij')
    gx = xx.float()[None] + f[:, 0]
    gy = yy.float()[None] + f[:, 1]
    return F.grid_sample(x, torch.stack([2 * gx / (w - 1) - 1, 2 * gy / (h - 1) - 1], -1),
                         align_corners=True, padding_mode='border')


def main(cfg_path):
    dev = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev).eval()
    to_t = transforms.ToTensor()
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    rep = json.loads(Path('save/jump_report.json').read_text())

    rows = []
    for name, d in rep.items():
        vd = VID / name
        if not vd.is_dir():
            continue
        vf = sorted(vd.glob('*.png'))
        bad = set()
        for L in d['bad_windows']:
            bad.update(range(max(L - G, 0), L + G + 1))
        picks = [L for L in range(0, len(vf) - G, 48) if L not in bad]
        for L in picks:
            a, b = ld(vf[L]), ld(vf[L + G])
            g = ld(vf[L + G // 2])
            with torch.inference_mode():
                f = m.spynet(a, b)
                # the model itself uses -t*flow_01 (see compute_flow_res_sup:
                # flow_warp(vis_0, -f_mid_0)), so the sign matters
                wa = warp(a, -0.5 * f)
                wa_wrong = warp(a, 0.5 * f)
            mag = float(f.norm(dim=1).mean())
            base = float((a - g).abs().mean())
            wrp = float((wa - g).abs().mean())
            wrp_w = float((wa_wrong - g).abs().mean())
            rows.append((name, L, mag, base, wrp, base - wrp, wrp_w))
            print('%-11s L%-5d |f|%6.2f  base %.4f  warp(-) %.4f  gain %+.4f   '
                  'warp(+) %.4f'
                  % (name, L, mag, base, wrp, base - wrp, wrp_w), flush=True)

    r = np.array([x[2:] for x in rows], dtype=np.float64)
    print()
    print('%-12s %6s %9s %9s %9s %9s' %
          ('|f01| px', 'n', 'base L1', 'warp L1', 'gain', 'help%'))
    print('-' * 60)
    for lo, hi in BUCKETS:
        sel = (r[:, 0] >= lo) & (r[:, 0] < hi)
        if not sel.any():
            continue
        print('%-12s %6d %9.4f %9.4f %+9.4f %8.1f%%'
              % ('[%d,%d)' % (lo, hi), sel.sum(), r[sel, 1].mean(),
                 r[sel, 2].mean(), r[sel, 3].mean(),
                 100.0 * (r[sel, 3] > 0).mean()))
    print()
    print('overall: flow helps in %d/%d windows (%.0f%%), mean gain %+.4f'
          % ((r[:, 3] > 0).sum(), len(r), 100.0 * (r[:, 3] > 0).mean(), r[:, 3].mean()))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'configs/train/train-m3svd-reg.yaml')
