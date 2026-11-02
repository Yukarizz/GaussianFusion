"""Visual check on the bus window that every metric disagreed about.

1230_1154 frame 368 is the case where the model beats the blend by PSNR on the
bumper yet the blend shows two wheels. Here: target, blend, RIFE on both
modalities, and RIFE visible + true IR middle. CPU only -- the GPUs are training.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import kornia
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
ONNX = '/home/zeyang/vfi/rife49.onnx'
to_t = transforms.ToTensor()
sess = ort.InferenceSession(ONNX, providers=['CPUExecutionProvider'])
CLIP, L, G = '1230_1154', 368, 8


def rife(a, b, t=0.5):
    o = sess.run(None, {'img0': a.numpy().astype(np.float32),
                        'img1': b.numpy().astype(np.float32),
                        'timestep': np.array([t], dtype=np.float32)})[0]
    return torch.from_numpy(o).clamp(0, 1)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


vf = sorted((VID / CLIP).glob('*.png'))
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0)
a, b = ld(vf[L]), ld(vf[L + G])
ia, ib = ld(IRDIR / CLIP / vf[L].name), ld(IRDIR / CLIP / vf[L + G].name)
g_, ig = ld(vf[L + G // 2]), ld(IRDIR / CLIP / vf[L + G // 2].name)

with torch.no_grad():
    T = ftgt(g_, ig)
    blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
    vm, im = rife(a, b), rife(ia, ib)
    dual = ftgt(vm, im)
    irgt = ftgt(vm, ig)

panels = [('GT visible', g_), ('GT fused T', T), ('blend', blend),
          ('RIFE vis, GT IR', irgt), ('RIFE both (dual)', dual), ('GT IR', ig)]

# the bus sits in the middle band; keep the wheel and the lettering
H, W = T.shape[2], T.shape[3]
box = (int(W * 0.30), int(H * 0.42), int(W * 0.72), int(H * 0.86))
tw, th = box[2] - box[0], box[3] - box[1]
scale = 2
rows = [(' '.join([''] * 12)), ]
tiles = []
for name, x in panels:
    im_ = transforms.ToPILImage()(x[0].clamp(0, 1).cpu())
    im_ = im_.crop(box).resize((tw * scale, th * scale), Image.LANCZOS)
    tiles.append((name, im_))
gap = 8
out = Image.new('RGB', (len(tiles) * (tw * scale + gap), th * scale + 26), 'white')
for i, (name, t) in enumerate(tiles):
    out.paste(t, (i * (tw * scale + gap), 26))
from PIL import ImageDraw
d = ImageDraw.Draw(out)
for i, (name, _) in enumerate(tiles):
    d.text((i * (tw * scale + gap) + 6, 6), name, fill='black')
Path('save').mkdir(exist_ok=True)
out.save('save/bus_rife_cmp.png')
print('wrote save/bus_rife_cmp.png', out.size)
