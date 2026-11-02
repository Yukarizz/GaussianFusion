"""Renderer or flow? Feed the model the same frame twice.

If out = model(a, ia, a, ia) is a sharp copy of a, the gaussian renderer, the
splatting math and the decoder are all fine, and the smear on the crowd clip can
only come from the flow. If out is already a smear with zero displacement, the
renderer is broken and no flow improvement will help.

Reported per clip: PSNR/mean-abs of out vs a, plus the same for a normal
(a, b) pair for reference.
"""
import sys, os, numpy as np, torch, yaml
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image, ImageDraw
from torchvision import transforms
import models

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/vis_identity'); OUT.mkdir(parents=True, exist_ok=True)
G = 8
SEGS = [("1207_1712", 450), ("0114_1609", 815)]
CF = 'configs/train/train-m3svd-fres.yaml'
CK = 'save/run_fres_v1/epoch_3.pth'

cfg = yaml.safe_load(open(CF))
m = models.make(cfg['model']).to(dev)
sd = torch.load(CK, map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()
npil = transforms.ToPILImage()


def lab(img, t):
    d = ImageDraw.Draw(img); d.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    d.text((4, 4), t, fill=(255, 255, 255)); return img


for clip, L in SEGS:
    vf = sorted((VR / clip).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    with torch.inference_mode():
        same = m(a, ia, a, ia, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        diff = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
    d1 = float((same - a).abs().mean().item())
    d2 = float((diff - a).abs().mean().item())
    print('%-11s  out(a,a) vs a: %.4f      out(a,b) vs a: %.4f' % (clip, d1, d2), flush=True)
    canvas = Image.new('RGB', (640 * 3, 480), (20, 20, 20))
    canvas.paste(lab(npil(a[0].cpu()), 'input a'), (0, 0))
    canvas.paste(lab(npil(same[0].cpu()), 'out(a,a)  mae %.4f' % d1), (640, 0))
    canvas.paste(lab(npil(diff[0].cpu()), 'out(a,b)  mae %.4f' % d2), (1280, 0))
    canvas.save(OUT / ('ident_%s.png' % clip))
