"""Render the three checkpoints (baseline / sharp_v1 / sharp_v2) on the same
scenes and times, with chroma reprojection applied so every panel is exactly
the delivered image.  One model load per checkpoint, 6 renders each.
"""
import argparse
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
OUT = os.path.join(GF, 'results_viz/qual/ckpt_compare')
to_t = T.ToTensor()

# scene, anchor0, anchor1, target@anchor, target@mid
SCENES = [
    ('1230_1154', 365, 373, 365, 369),
    ('0117_1620', 132, 140, 132, 136),
    ('0114_1551', 377, 385, 377, 381),
]


def path(scene, mod, idx):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, scene, '%06d.png' % idx)


def arr(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0


def tensor(p, device):
    return to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(device)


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


def save(a, p):
    Image.fromarray((np.clip(a, 0, 1) * 255).round().astype(np.uint8)).save(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--dense', action='store_true',
                    help='force full-resolution Gaussian grid (4x density)')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    os.makedirs(OUT, exist_ok=True)
    model = load_model(args.ckpt, args.config, device).eval()
    if args.dense:
        model.motion_force_dense = True
        print('[render] dense Gaussian grid enabled')

    for scene, a0, a1, tgt_a, tgt_m in SCENES:
        # fusion targets
        for tag, tframe in (('anchor', tgt_a), ('mid', tgt_m)):
            v = arr(path(scene, 'vis', tframe))
            i = arr(path(scene, 'ir', tframe))
            yv, cb, cr = ycc(v)
            yi, _, _ = ycc(i)
            save(rgb(np.maximum(yv, yi), cb, cr),
                 os.path.join(OUT, 'target_%s_%s.png' % (scene, tag)))

        cases = [
            ('anchor', a0, a0 + 1, 0.125, a0, a0 + 1),
            ('mid', a0, a1, 0.5, a0, a1),
        ]
        for tag, r0, r1, tau, c0, c1 in cases:
            with torch.inference_mode():
                pred = model(tensor(path(scene, 'vis', r0), device),
                             tensor(path(scene, 'ir', r0), device),
                             tensor(path(scene, 'vis', r1), device),
                             tensor(path(scene, 'ir', r1), device),
                             scale=(1.0, 1.0), tau=tau)
            p = pred.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
            y, _, _ = ycc(p)
            _, cb0, cr0 = ycc(arr(path(scene, 'vis', c0)))
            _, cb1, cr1 = ycc(arr(path(scene, 'vis', c1)))
            q = rgb(y, (1 - tau) * cb0 + tau * cb1, (1 - tau) * cr0 + tau * cr1)
            save(q, os.path.join(OUT, '%s_%s_%s.png' % (args.tag, scene, tag)))
            print('[render] saved', args.tag, scene, tag)


if __name__ == '__main__':
    main()
