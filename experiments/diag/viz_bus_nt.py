"""Panel comparison on the one window in the clean set with real rigid motion.

`1230_1154` is a bus crossing the frame at ~23 px/window. Every other window in
`clean_motion.json` turned out to be rolling smoke or defocused fog, where
nothing has a crisp silhouette to duplicate, so this clip is the only honest test
of ghosting.

Panels: target, double exposure, SpyNet renderer, and the two RIFE-flow variants
(untrained hybrid vs the 2-epoch fine-tune) so the effect of the fine-tune is
visible rather than argued.
"""
import sys
from pathlib import Path

import kornia
import torch
import yaml
from PIL import Image, ImageDraw
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
CLIP, L, G = '1230_1154', int(sys.argv[1]) if len(sys.argv) > 1 else 368, 8


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_model(ckpt, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


vf = sorted((VID / CLIP).glob('*.png'))
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
a, b = ld(vf[L]), ld(vf[L + G])
ia, ib = ld(IRDIR / CLIP / vf[L].name), ld(IRDIR / CLIP / vf[L + G].name)
g_, ig = ld(vf[L + G // 2]), ld(IRDIR / CLIP / vf[L + G // 2].name)

reg = load_model('save/run_reg_v1/best.pth', 'configs/train/train-m3svd-reg.yaml')
rif = load_model('save/run_rife_v1/best.pth', 'configs/train/train-m3svd-rife.yaml')
tau = torch.tensor([0.5], device=dev)

with torch.inference_mode():
    T = ftgt(g_, ig)
    blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
    y_reg = reg(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_reg = (y_reg[0] if isinstance(y_reg, tuple) else y_reg).clamp(0, 1)
    y_rif = rif(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_rif = (y_rif[0] if isinstance(y_rif, tuple) else y_rif).clamp(0, 1)
    # the untrained hybrid: reg weights driven by the frozen RIFE flow
    rif.load_state_dict(reg.state_dict(), strict=False)
    y_nt = rif(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_nt = (y_nt[0] if isinstance(y_nt, tuple) else y_nt).clamp(0, 1)

def _ps(o):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


for _n, _o in (('reg', y_reg), ('nt', y_nt), ('rife', y_rif), ('blend', blend)):
    print('PSNR %-6s %.2f' % (_n, _ps(_o)))

panels = [(('GT visible', ''), g_), (('GT fused T', ''), T),
          (('blend', 'double exposure'), blend),
          (('SpyNet flow', 'reg (baseline)'), y_reg),
          (('RIFE flow', 'untrained hybrid'), y_nt),
          (('RIFE flow', '2-epoch fine-tune'), y_rif)]

H, W = T.shape[2], T.shape[3]
# the bus: keep wheels and the lettering on the body
box = (int(W * 0.30), int(H * 0.42), int(W * 0.72), int(H * 0.86))
tw, th = box[2] - box[0], box[3] - box[1]
scale = 2
tiles = []
for name, x in panels:
    im_ = transforms.ToPILImage()(x[0].clamp(0, 1).cpu())
    tiles.append((name, im_.crop(box).resize((tw * scale, th * scale), Image.LANCZOS)))

gap, hdr, ncol = 10, 30, 3
nrow = (len(tiles) + ncol - 1) // ncol
cw, ch = tw * scale, th * scale + hdr
out = Image.new('RGB', (ncol * cw + (ncol - 1) * gap, nrow * ch + (nrow - 1) * gap), 'white')
d = ImageDraw.Draw(out)
for i, (name, t) in enumerate(tiles):
    cx, cy = i % ncol, i // ncol
    x0, y0 = cx * (cw + gap), cy * (ch + gap)
    out.paste(t, (x0, y0 + hdr))
    label = name[0] + ((' \u2014 ' + name[1]) if name[1] else '')
    d.text((x0 + 8, y0 + 8), label, fill='black')
Path('save').mkdir(exist_ok=True)
out.save('save/bus_rife_nt.png')
print('wrote save/bus_rife_nt.png', out.size)
