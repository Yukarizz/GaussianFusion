"""Large, single-candidate diagnostic: is the bus body moving, is it occluded?

Panels, each at native 640x480:
  1. visible anchor t-4
  2. the 50/50 anchor blend that the figure puts in column one
  3. |tau*f01| on its own, with the top-30% contour
  4. visible frame at t with the same contour and the flow field drawn

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/probe_bus.py \
        --scene 1230_1154 --t 334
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
from eval_tau import arr, path as dpath

to_t = T.ToTensor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--t', type=int, default=334)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--q', type=float, default=0.70)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()
    a0, a1 = args.t - args.gap // 2, args.t + args.gap // 2

    def tens(mod, i):
        return to_t(Image.open(dpath(args.scene, mod, i)).convert('RGB')
                    ).unsqueeze(0).to(dev)

    v0, v1 = tens('vis', a0), tens('vis', a1)
    with torch.inference_mode():
        f01, _ = m.rife(v0, v1, torch.full((1,), 0.5, device=dev))
        f = (0.5 * f01)[0].float().cpu().numpy()
    mag = np.linalg.norm(f, axis=0)
    msk = mag >= float(np.quantile(mag, args.q))
    blend = 0.5 * (arr(dpath(args.scene, 'vis', a0)) + arr(dpath(args.scene, 'vis', a1)))
    vt = arr(dpath(args.scene, 'vis', args.t))

    fig, axs = plt.subplots(2, 2, figsize=(9.6, 7.2))
    for a, img, ttl in ((axs[0, 0], arr(dpath(args.scene, 'vis', a0)), 'vis a0=%d' % a0),
                        (axs[0, 1], blend, 'blend a0+a1')):
        a.imshow(img)
        a.set_title(ttl, fontsize=8)
    axs[1, 0].imshow(mag, cmap='inferno', vmin=0, vmax=np.quantile(mag, 0.995))
    axs[1, 0].contour(msk, levels=[0.5], colors='#25e9ff', linewidths=0.8)
    axs[1, 0].set_title('|tau f01|  med %.1f  q%.0f %.1f  max %.1f'
                        % (np.median(mag), 100 * args.q, np.quantile(mag, args.q),
                           mag.max()), fontsize=8)
    axs[1, 1].imshow(vt)
    ys, xs = np.mgrid[0:mag.shape[0]:16, 0:mag.shape[1]:16]
    axs[1, 1].quiver(xs, ys, f[0][::16, ::16], f[1][::16, ::16],
                     color='#25e9ff', scale=1, width=0.0018)
    axs[1, 1].contour(msk, levels=[0.5], colors='#ffd35a', linewidths=0.8)
    axs[1, 1].set_title('vis t=%d + flow' % args.t, fontsize=8)
    for a in axs.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.3)
    out = args.out or 'results_viz/paper/probe_bus_%d.png' % args.t
    fig.savefig(out, dpi=150)
    print('wrote', out, ' top-30%% area %.1f%%' % (100 * msk.mean()))


if __name__ == '__main__':
    main()
