"""Round-42 evaluator: the four numbers that decide whether to adopt a ckpt.

  lapY       luminance high-frequency energy (sharpness -- MUST NOT regress)
  PSNR       against max-Y fusion target
  gridY      2x2 checker response on luminance (the dotted grid artefact)
  gridY_roi  same, restricted to the diagnostic ROI of each scene
  ghost      projection of (pred - target) onto the double-exposure direction
             (only meaningful at tau=1/2; blend = 1.0, current ckpts ~0.36)

All renders go through chroma reprojection (predicted Y + visible CbCr), i.e.
exactly the delivered image.  --compare also evaluates a reference ckpt and
prints the deltas.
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

# scene, anchor0(frame used at tau=1/8), anchor1, target@anchor, target@mid,
# diagnostic ROI (x0,y0,x1,y1) in 640x480 coordinates
SCENES = [
    ('1230_1154', 365, 373, 365, 369, (210, 195, 540, 443)),
    ('0117_1620', 132, 140, 132, 136, (330, 130, 560, 390)),
    ('0114_1551', 377, 385, 377, 381, (250, 200, 570, 440)),
]


def png(scene, mod, idx):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return np.asarray(Image.open(os.path.join(D, sub, scene, '%06d.png' % idx))
                      .convert('RGB'), dtype=np.float32) / 255.0


def frame(scene, mod, idx, device):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(os.path.join(D, sub, scene, '%06d.png' % idx))
                .convert('RGB')).unsqueeze(0).to(device)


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


def fusion_target(v, i):
    yv, cb, cr = ycc(v)
    yi, _, _ = ycc(i)
    return rgb(np.maximum(yv, yi), cb, cr)


def lap_y(a):
    y = ycc(a)[0] * 255
    return float(np.abs(4 * y[1:-1, 1:-1] - y[:-2, 1:-1] - y[2:, 1:-1]
                        - y[1:-1, :-2] - y[1:-1, 2:]).mean())


def grid_y(a, roi=None):
    """Mean |2x2 checker| in 8-bit luminance units."""
    y = ycc(a)[0] * 255
    if roi is not None:
        x0, y0, x1, y1 = roi
        y = y[y0:y1, x0:x1]
    r = (y[:-1, :-1] - y[:-1, 1:] - y[1:, :-1] + y[1:, 1:]) * 0.5
    return float(np.abs(r).mean())


def ghost_coef(pred_y, target_y, ghost_ref_y):
    e = pred_y - target_y
    g = ghost_ref_y - target_y
    den = float((g * g).mean())
    return float((e * g).mean() / den) if den > 1e-9 else float('nan')


def evaluate(model, device):
    out = {}
    for scene, a0, a1, tgt_anchor, tgt_mid, roi in SCENES:
        v0, i0 = png(scene, 'vis', a0), png(scene, 'ir', a0)
        v0b = png(scene, 'vis', a0 + 1)
        v1, i1 = png(scene, 'vis', a1), png(scene, 'ir', a1)
        i0b = png(scene, 'ir', a0 + 1)

        _, cb0, cr0 = ycc(v0)
        _, cbb, crb = ycc(v0b)
        _, cb1, cr1 = ycc(v1)

        cases = [
            ('anchor', a0, a0 + 1, 0.125,
             0.875 * cb0 + 0.125 * cbb, 0.875 * cr0 + 0.125 * crb,
             tgt_anchor, (v0, i0, v0b, i0b, 0.125)),
            ('tau05', a0, a1, 0.5,
             0.5 * (cb0 + cb1), 0.5 * (cr0 + cr1),
             tgt_mid, (v0, i0, v1, i1, 0.5)),
        ]
        for tag, t0, t1, tau, cb, cr, tframe, gmat in cases:
            x0 = frame(scene, 'vis', t0, device)
            z0 = frame(scene, 'ir', t0, device)
            x1 = frame(scene, 'vis', t1, device)
            z1 = frame(scene, 'ir', t1, device)
            with torch.inference_mode():
                pred = model(x0, z0, x1, z1, scale=(1.0, 1.0), tau=tau)
            p = pred.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
            q = rgb(ycc(p)[0], cb, cr)          # chroma reprojection

            T = fusion_target(png(scene, 'vis', tframe), png(scene, 'ir', tframe))
            ty = np.maximum(ycc(png(scene, 'vis', tframe))[0],
                            ycc(png(scene, 'ir', tframe))[0])
            gv0, gi0, gv1, gi1, w = gmat
            gy = np.maximum((1 - w) * ycc(gv0)[0] + w * ycc(gv1)[0],
                            (1 - w) * ycc(gi0)[0] + w * ycc(gi1)[0])

            out['%s/%s' % (scene, tag)] = dict(
                lap=round(lap_y(q), 3),
                psnr=round(float(10 * np.log10(1 / max(((q - T) ** 2).mean(), 1e-12))), 3),
                grid=round(grid_y(q), 4),
                grid_roi=round(grid_y(q, roi), 4),
                ghost=round(ghost_coef(ycc(q)[0], ty, gy), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--compare', action='store_true')
    ap.add_argument('--baseline', default='save/run_sharp_v2/best.pth')
    ap.add_argument('--baseline_config', default='configs/train/train-m3svd-sharp_v2.yaml')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    res = evaluate(load_model(args.ckpt, args.config, device).eval(), device)
    ref = None
    if args.compare:
        ref = evaluate(load_model(args.baseline, args.baseline_config, device).eval(),
                       device)

    print('%-24s %8s %8s %8s %9s %8s' %
          ('case', 'lapY', 'PSNR', 'gridY', 'gridROI', 'ghost'))
    for k, v in res.items():
        line = '%-24s %8.2f %8.2f %8.3f %9.3f %8.4f' % (
            k, v['lap'], v['psnr'], v['grid'], v['grid_roi'], v['ghost'])
        if ref:
            b = ref[k]
            line += '  | v2 %6.2f %6.2f %6.3f %7.3f %6.4f  d=(%+.2f,%+.2f,%+.3f,%+.4f)' % (
                b['lap'], b['psnr'], b['grid'], b['grid_roi'], b['ghost'],
                v['lap'] - b['lap'], v['psnr'] - b['psnr'],
                v['grid'] - b['grid'], v['ghost'] - b['ghost'])
        print(line)

    if args.out:
        payload = {'ckpt': args.ckpt, 'metrics': res}
        if ref:
            payload['reference'] = ref
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        print('saved', args.out)


if __name__ == '__main__':
    main()
