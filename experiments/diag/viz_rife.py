"""Run an off-the-shelf VFI (RIFE 4.9, ONNX) on the same pairs and look.

The complaint is that published interpolation results never look as broken as ours,
so the pipeline needs an external reference on identical inputs. RIFE is the right
control: same two anchors, same timestep, no fusion, no gaussians, ~21 MB, CPU.

Outputs a 5-column grid per clip, GT | double exposure | RIFE | fres_v1 | ml2_v1,
plus a 3x object crop of the same five, so the comparison can be made by eye
without trusting any metric.
"""
import sys, os, numpy as np, torch, yaml, kornia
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
OUT = Path('save/vis_rife')
OUT.mkdir(parents=True, exist_ok=True)
ONNX = '/home/zeyang/vfi/rife49.onnx'
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
MODELS = [('fres_v1', 'save/run_fres_v1/epoch_3.pth', 'configs/train/train-m3svd-fres.yaml'),
          ('ml2_v1', 'save/run_ml2_v1/epoch_3.pth', 'configs/train/train-m3svd-ml2.yaml')]

import onnxruntime as ort
sess = ort.InferenceSession(ONNX, providers=['CPUExecutionProvider'])
NIN = [i.name for i in sess.get_inputs()]
print('rife inputs', NIN, flush=True)


def rife(a, b, t=0.5):
    """a, b: 1x3xHxW float in [0,1] on CPU."""
    o = sess.run(None, {'img0': a.numpy().astype(np.float32),
                        'img1': b.numpy().astype(np.float32),
                        'timestep': np.array([t], dtype=np.float32)})[0]
    return torch.from_numpy(o).clamp(0, 1)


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


nets = [(nm, load(ck, cf)) for nm, ck, cf in MODELS]
npil = transforms.ToPILImage()
W, H, BS, S = 640, 480, 160, 3
CW = BS * S


def lab(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, 18], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 255))
    return img


rows = []
for clip, L in SEGS:
    vf = sorted((VR / clip).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0)
    a0, b0 = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name).to(dev), ld(IRDIR / clip / vf[L + G].name).to(dev)
    g0, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name).to(dev)
    with torch.inference_mode():
        a, b = a0.to(dev), b0.to(dev)
        g = g0.to(dev)
        T = ftgt(g, ig)
        bvis = (0.5 * a + 0.5 * b).clamp(0, 1)
        r = rife(a0, b0, 0.5).to(dev)
        outs = {nm: net(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
                for nm, net in nets}
        ps = lambda x, y: float(-10 * torch.log10(((x - y) ** 2).mean() + 1e-12))
        d = (a - b).abs().mean(1, keepdim=True)
        pooled = torch.nn.functional.avg_pool2d(d, BS)
        idx = int(pooled.flatten().argmax().item())
        bh, bw = pooled.shape[2], pooled.shape[3]
        by, bx = min((idx // bw) * BS, H - BS), min((idx % bw) * BS, W - BS)

    pil = lambda x: npil(x[0].clamp(0, 1).cpu())
    crop = lambda x: npil(torch.nn.functional.interpolate(
        x[:, :, by:by + BS, bx:bx + BS], scale_factor=S, mode='nearest')[0].clamp(0, 1).cpu())

    cells = [('GT middle', g), ('double exposure', bvis), ('RIFE 4.9', r),
             ('fres_v1', outs['fres_v1']), ('ml2_v1', outs['ml2_v1'])]
    canvas = Image.new('RGB', (W * 5, 2 * (H + 18)), (20, 20, 20))
    for i, (t, x) in enumerate(cells):
        canvas.paste(lab(pil(x).resize((W, H)), '%s  ->T %.2f' % (t, ps(x, T))), (i * W, 0))
        canvas.paste(lab(crop(x), '%s 3x' % t), (i * CW, H + 18))
    canvas.save(OUT / ('%s_gap%d.png' % (clip, G)))
    rows.append((clip, ps(r, T), ps(bvis, T), ps(outs['fres_v1'], T), ps(outs['ml2_v1'], T)))
    print('%-11s RIFE %.2f  blend %.2f  fres %.2f  ml2 %.2f  (dB vs T)'
          % rows[-1], flush=True)

print()
print('%-11s %8s %8s %8s %8s' % ('clip', 'RIFE', 'blend', 'fres', 'ml2'))
for r_ in rows:
    print('%-11s %8.2f %8.2f %8.2f %8.2f' % r_)
m = np.array([r_[1:] for r_ in rows]).mean(0)
print('%-11s %8.2f %8.2f %8.2f %8.2f' % ('MEAN', m[0], m[1], m[2], m[3]))
