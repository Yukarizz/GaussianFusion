"""Feed the model the true middle frame twice: zero displacement, ideal input.

If aux_vis then reproduces g sharply, the decoder is fine and the blur comes from
the flow/feature path.  If it stays soft, the decoder itself learned "output the
low-frequency mean" and no flow fix will help.
"""
import sys
import os
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

sys.path.insert(0, '.')
import models

os.environ['OVERFIT_REGRESS_OUT'] = '1'

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1609", 815)]
G = 8


def hf(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    return float((F.conv2d(x, k, padding=1, groups=3) ** 2).mean()) * 1e4


def main(ckpt, cfg_path):
    dev = 'cuda'
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    to_t = transforms.ToTensor()
    load = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    tau = torch.tensor([0.5], device=dev)

    print('%-11s %-22s %8s %8s' % ('clip', 'case', 'L1 vs g', 'HF*1e4'))
    print('-' * 54)
    for video, L in SEGS:
        vf = sorted((VID / video).glob('*.png'))
        a, b = load(vf[L]), load(vf[L + G])
        ia, ib = load(IRDIR / video / vf[L].name), load(IRDIR / video / vf[L + G].name)
        g = load(vf[L + G // 2])
        ig = load(IRDIR / video / vf[L + G // 2].name)
        with torch.inference_mode():
            _ = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            av_real = m._aux_outputs['vis_tau'].clamp(0, 1)
            _ = m(g, ig, g, ig, scale=(1.0, 1.0), tau=tau)
            av_gg = m._aux_outputs['vis_tau'].clamp(0, 1)
        for tag, x in (('aux_vis | real anchors', av_real),
                       ('aux_vis | g,g (ideal)', av_gg)):
            print('%-11s %-22s %8.4f %8.1f'
                  % (video, tag, float((x - g).abs().mean()), hf(x)), flush=True)
        print('%-11s %-22s %8.4f %8.1f' % (video, 'GT g (reference)', 0.0, hf(g)),
              flush=True)
        print()


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
