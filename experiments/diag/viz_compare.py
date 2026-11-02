"""Visual verdict: side-by-side frames for the large-motion clips.

Metrics have been giving contradictory answers for several rounds, so this probe
produces nothing but pixels. For each clip it lays out

  row 1   visible left anchor | visible right anchor | visible middle (GT) | fusion target T
  row 2   double exposure | fres_v1 | ml2_v1 | oracle per-pixel pick
  row 3   3x zoom on the moving object for GT / double exposure / fres_v1 / ml2_v1

Row 3 is the only one that matters for the ghosting question: at 640x480 the
smearing is a couple of pixels wide and invisible in a full-frame view.
"""
import sys, os, numpy as np, torch, yaml, kornia
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from models.gaussian_fusion import flow_warp

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/vis_cmp')
OUT.mkdir(parents=True, exist_ok=True)
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]

MODELS = [('fres_v1', 'save/run_fres_v1/epoch_3.pth', 'configs/train/train-m3svd-fres.yaml'),
          ('ml2_v1', 'save/run_ml2_v1/epoch_3.pth', 'configs/train/train-m3svd-ml2.yaml')]


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load(ck, cf):
    cfg = yaml.safe_load(open(cf))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ck, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False); m.eval()
    return m


nets = []
for nm, ck, cf in MODELS:
    nets.append((nm, load(ck, cf)))
print('loaded', [n for n, _ in nets], flush=True)

npil = transforms.ToPILImage()


def lab(img, text):
    """Stamp a label bar onto the top of a PIL image."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 255))
    return img


for clip, L in SEGS:
    vf = sorted((VR / clip).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    tau = 0.5
    tt = torch.tensor([tau], device=dev)

    with torch.inference_mode():
        bvis = (0.5 * a + 0.5 * b).clamp(0, 1)
        T = ftgt(g, ig)
        outs = {}
        for nm, net in nets:
            outs[nm] = net(a, ia, b, ib, scale=(1.0, 1.0), tau=tt).clamp(0, 1)
        # oracle per-pixel pick between the two warped fusion candidates
        sp = nets[0][1]
        f01 = sp.spynet(a, b); f10 = sp.spynet(b, a)
        c0 = ftgt(flow_warp(a, -tau * f01), flow_warp(ia, -tau * f01))
        c1 = ftgt(flow_warp(b, -(1 - tau) * f10), flow_warp(ib, -(1 - tau) * f10))
        e0 = (c0 - T).abs().mean(1, keepdim=True)
        e1 = (c1 - T).abs().mean(1, keepdim=True)
        orc = torch.where(e0 <= e1, c0, c1)
        # moving-object window: 160x160 block with the largest mean flow
        mag = f01.norm(dim=1, keepdim=True)
        bs = 160
        hh, ww = mag.shape[2] // bs, mag.shape[3] // bs
        pooled = torch.nn.functional.avg_pool2d(mag[:, :, :hh * bs, :ww * bs], bs)
        idx = int(pooled.flatten().argmax().item())
        by, bx = (idx // ww) * bs, (idx % ww) * bs

    def pil(x):
        return npil(x[0].clamp(0, 1).cpu())

    def crop(x, s=3):
        c = x[:, :, by:by + bs, bx:bx + bs]
        c = torch.nn.functional.interpolate(c, scale_factor=s, mode='nearest')
        return npil(c[0].clamp(0, 1).cpu())

    row1 = [('vis left', pil(a)), ('vis right', pil(b)),
            ('GT middle (vis)', pil(g)), ('fusion target T', pil(T))]
    row2 = [('double exposure', pil(bvis)), ('fres_v1', pil(outs['fres_v1'])),
            ('ml2_v1', pil(outs['ml2_v1'])), ('oracle pick', pil(orc))]
    row3 = [("GT middle 3x", crop(g)), ("blend 3x", crop(bvis)),
            ("fres_v1 3x", crop(outs['fres_v1'])), ("ml2_v1 3x", crop(outs['ml2_v1']))]

    W, H = 640, 480
    canvas = Image.new('RGB', (W * 4, (H + 18) * 2 + (bs * 3 + 18)), (20, 20, 20))
    for i, (t, im) in enumerate(row1 + row2):
        r, c = i // 4, i % 4
        canvas.paste(lab(im.resize((W, H)), t), (c * W, r * (H + 18)))
    y0 = 2 * (H + 18)
    for i, (t, im) in enumerate(row3):
        canvas.paste(lab(im, t), (i * bs * 3, y0))
    p = OUT / ('%s_gap%d.png' % (clip, G))
    canvas.save(p)
    print('saved', p, 'crop@(%d,%d)' % (bx, by), flush=True)
