"""Scan a window of frames for a bus pair whose body actually moves.

Prints the motion statistics of |tau*f01| for candidate pairs around t in the
given window and dumps a sheet (visible frame with the flow field laid over it,
infrared frame) so the choice is made by looking, not by a heuristic.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/scan_bus.py \
        --scene 1230_1154 --lo 318 --hi 342 --step 4
"""
import argparse
import os
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np

to_t = T.ToTensor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--lo', type=int, default=318)
    ap.add_argument('--hi', type=int, default=342)
    ap.add_argument('--step', type=int, default=4)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--out', default='results_viz/paper/scan_bus.png')
    args = ap.parse_args()

    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()
    ts = list(range(args.lo, args.hi + 1, args.step))

    fig, axes = plt.subplots(len(ts), 2, figsize=(4.4, 1.32 * len(ts)))
    for r, tm in enumerate(ts):
        a0, a1 = tm - args.gap // 2, tm + args.gap // 2
        g = lambda mod, i: to_t(Image.open(dpath(args.scene, mod, i))
                                .convert('RGB')).unsqueeze(0).to(dev)
        v0, v1 = g('vis', a0), g('vis', a1)
        with torch.inference_mode():
            f01, _ = m.rife(v0, v1, torch.full((1,), 0.5, device=dev))
            mag = (0.5 * f01).norm(dim=1)[0].float().cpu().numpy()
        q70 = float(np.quantile(mag, 0.70))
        big = float((mag > 6).mean())

        vis = arr(dpath(args.scene, 'vis', tm))
        ax = axes[r, 0]
        ax.imshow(vis)
        ax.imshow(mag, cmap='inferno', alpha=0.45,
                  vmin=0, vmax=max(np.quantile(mag, 0.995), 1e-3))
        ax.contour(mag >= q70, levels=[0.5], colors=['#25e9ff'], linewidths=0.4)
        ax.set_title('t=%d  med %.1f  q70 %.1f  >6px %.1f%%'
                     % (tm, np.median(mag), q70, 100 * big),
                     fontsize=4.2, pad=1.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax = axes[r, 1]
        ax.imshow(arr(dpath(args.scene, 'ir', tm)))
        ax.set_xticks([]); ax.set_yticks([])
        print('t=%3d  a0=%3d a1=%3d  median %5.1f  q70 %5.1f  >6px %5.1f%%'
              % (tm, a0, a1, np.median(mag), q70, 100 * big))
    fig.tight_layout(pad=0.25)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=220)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
