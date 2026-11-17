"""Evaluate a finetuned checkpoint on the three qualitative scenes.

Reports the three numbers that matter for the current round:
  lapY    - luminance high-frequency energy (sharpness)
  PSNR    - against the max-Y fusion target
  checker - chroma 2x2 grid artefact (should be ~0 after reprojection)

All renders go through chroma reprojection (predicted Y + visible CbCr), i.e.
exactly the image that is delivered.  With --compare, the frozen baseline
checkpoint is evaluated as well and the deltas are printed.

    python eval_sharp.py --ckpt save/run_sharp_v1/best.pth \
        --config configs/train/train-m3svd-sharp_v1.yaml --gpu 0 --compare
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)

from demo_fusion import load_model  # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()

# scene, anchor0, anchor1, target@anchor(== a0), target@mid
SCENES = [
    ('1230_1154', 365, 373, 365, 369),
    ('0117_1620', 132, 140, 132, 136),
    ('0114_1551', 377, 385, 377, 381),
]


def frame(scene, mod, idx, device):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    p = os.path.join(D, sub, scene, '%06d.png' % idx)
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(device)


def np_rgb(t):
    return t.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def png(scene, mod, idx):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    p = os.path.join(D, sub, scene, '%06d.png' % idx)
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def ycc(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (0.299 * r + 0.587 * g + 0.114 * b,
            -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5,
            0.5 * r - 0.418688 * g - 0.081312 * b + 0.5)


def rgb(y, cb, cr):
    r = y + 1.402 * (cr - 0.5)
    g = y - 0.344136 * (cb - 0.5) - 0.714136 * (cr - 0.5)
    b = y + 1.772 * (cb - 0.5)
    return np.clip(np.stack([r, g, b], -1), 0, 1)


def target(v, i):
    yv, cb, cr = ycc(v)
    yi, _, _ = ycc(i)
    return rgb(np.maximum(yv, yi), cb, cr)


def reproject(pred, cb, cr):
    y, _, _ = ycc(pred)
    return rgb(y, cb, cr)


def lap_y(a):
    y, _, _ = ycc(a)
    x = y * 255
    return float(np.abs(4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1]
                        - x[1:-1, :-2] - x[1:-1, 2:]).mean())


def checker(a):
    rg = (a[..., 0] - a[..., 1]) * 255
    bg = (a[..., 2] - a[..., 1]) * 255

    def c(z):
        z = z[:z.shape[0] // 2 * 2, :z.shape[1] // 2 * 2]
        return abs((z[0::2, 0::2] + z[1::2, 1::2]).mean()
                   - (z[0::2, 1::2] + z[1::2, 0::2]).mean())
    return float(c(rg) + c(bg))


def evaluate(model, device):
    out = {}
    for scene, a0, a1, tgt_anchor, tgt_mid in SCENES:
        # chroma from the two visible anchors, mixed by tau
        _, cb0, cr0 = ycc(png(scene, 'vis', a0))
        _, cb0b, cr0b = ycc(png(scene, 'vis', a0 + 1))
        _, cbm1, crm1 = ycc(png(scene, 'vis', a1))

        cases = [
            ('anchor', a0, a0 + 1, 0.125, 0.125 * cb0b + 0.875 * cb0,
             0.125 * cr0b + 0.875 * cr0, tgt_anchor),
            ('tau05', a0, a1, 0.5, 0.5 * (cb0 + cbm1), 0.5 * (cr0 + crm1), tgt_mid),
        ]
        for tag, t0, t1, tau, cb, cr, tframe in cases:
            v0 = frame(scene, 'vis', t0, device)
            i0 = frame(scene, 'ir', t0, device)
            v1 = frame(scene, 'vis', t1, device)
            i1 = frame(scene, 'ir', t1, device)
            with torch.inference_mode():
                pred = model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
            q = reproject(np_rgb(pred), cb, cr)
            T_ = target(png(scene, 'vis', tframe), png(scene, 'ir', tframe))
            out['%s/%s' % (scene, tag)] = dict(
                lap=round(lap_y(q), 3),
                psnr=round(float(10 * np.log10(1 / max(((q - T_) ** 2).mean(), 1e-12))), 3),
                checker=round(checker(q), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--baseline', default='save/run_tsr_tsr60/best.pth')
    ap.add_argument('--baseline_config', default='configs/train/train-m3svd-tsr60.yaml')
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = load_model(args.ckpt, args.config, device).eval()
    res = evaluate(model, device)

    if args.compare:
        base = load_model(args.baseline, args.baseline_config, device).eval()
        bres = evaluate(base, device)

    print('%-24s %8s %8s %8s' % ('case', 'lapY', 'PSNR', 'checker'))
    for k, v in res.items():
        line = '%-24s %8.2f %8.2f %8.4f' % (k, v['lap'], v['psnr'], v['checker'])
        if args.compare:
            b = bres[k]
            line += '   | base %6.2f %6.2f   d(lap)=%+5.2f d(psnr)=%+5.2f' % (
                b['lap'], b['psnr'], v['lap'] - b['lap'], v['psnr'] - b['psnr'])
        print(line)

    if args.out:
        payload = {'ckpt': args.ckpt, 'metrics': res}
        if args.compare:
            payload['baseline'] = bres
        with open(args.out, 'w') as f:
            json.dump(payload, f, indent=2)
        print('saved', args.out)


if __name__ == '__main__':
    main()
