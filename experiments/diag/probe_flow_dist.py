"""Is |f01| = 41 px a real displacement or a Spynet hallucination?

Report the distribution (mean is useless if a few sky/foliage pixels dominate),
plus how much of the frame actually moves, and dump a colour flow image.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1609", 815)]
G = 8


def main(cfg_path):
    dev = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev).eval()
    to_t = transforms.ToTensor()
    load = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    out = Path('save/vis_flowdist')
    out.mkdir(parents=True, exist_ok=True)

    print('%-11s %-6s %7s %7s %7s %7s %7s %7s' %
          ('clip', 'pair', 'mean', 'p50', 'p90', 'p99', 'max', '>8px%'))
    print('-' * 68)
    for video, L in SEGS:
        vf = sorted((VID / video).glob('*.png'))
        a, b = load(vf[L]), load(vf[L + G])
        g = load(vf[L + G // 2])
        with torch.inference_mode():
            fl = m.spynet(a, b)
            fg = m.spynet(a, g)
        for tag, f in (('a->b', fl), ('a->g', fg)):
            mag = f.norm(dim=1).flatten()
            q = lambda p: float(torch.quantile(mag, p))
            print('%-11s %-6s %7.2f %7.2f %7.2f %7.2f %7.1f %6.1f%%'
                  % (video, tag, float(mag.mean()), q(.5), q(.9), q(.99),
                     float(mag.max()), 100.0 * float((mag > 8).float().mean())),
                  flush=True)
            # colour flow image: hue = direction, value = magnitude/50
            ang = torch.atan2(f[0, 1], f[0, 0])
            mag2 = f[0].norm(dim=0)
            h = ((ang / (2 * np.pi)) % 1.0).cpu().numpy()
            s = np.ones_like(h)
            v = np.clip((mag2 / 50.0).cpu().numpy(), 0, 1)
            import colorsys
            hsv = np.stack([h, s, v], -1)
            rgb = np.zeros_like(hsv)
            for i in range(hsv.shape[0]):
                for j in range(hsv.shape[1]):
                    rgb[i, j] = colorsys.hsv_to_rgb(*hsv[i, j])
            Image.fromarray((rgb * 255).astype(np.uint8)).save(
                out / ('%s_%s.png' % (video, tag.replace('->', '_'))))
        print()


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'configs/train/train-m3svd-reg.yaml')
