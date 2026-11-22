"""Qualitative figure for the paper: GT | naive warp baseline | ours | error.

Rows are scenes; every panel carries its own PSNR so the reader does not have to
trust the caption.  The baseline column is the model's own `_warp_base`, i.e. the
max-Y fusion of its two warps with no correction applied, which is exactly the
row the task is scored against.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/viz_paper_qual.py
"""
import argparse
import os
import sys

sys.path.insert(0, '.')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import arr, maxy_y, path as dpath, psnr, y_np

to_t = T.ToTensor()
D = 'data/M3SVD/test'
OUT = 'results_viz/paper/qual.png'

CASES = [('1230_1154', 353, 'bus, 9.1 px median flow'),
         ('0118_1803', 297, 'smoke, 6.4 px'),
         ('0115_1834', 301, 'night crowd, 5.1 px')]


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--gap', type=int, default=8)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()

    fig, ax = plt.subplots(len(CASES), 4, figsize=(14.0, 3.05 * len(CASES)))
    for r, (s, a0, note) in enumerate(CASES):
        a1, tm = a0 + args.gap, a0 + args.gap // 2

        def tp(mod, i):
            sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
            return to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

        with torch.inference_mode():
            out = m(tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1),
                    scale=(1.0, 1.0), tau=0.5)
            floor = m._warp_base.float().clamp(0, 1)
            d = (m._res_pred.float()).norm(dim=1, keepdim=True)
        gt = np.stack([maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))] * 3, -1)
        gy = y_np(gt)
        o = np_img(out)
        f = np_img(floor)
        err = np.abs(y_np(o) - gy)
        vmax = float(np.quantile(err, 0.995))

        ax[r, 0].imshow(gt)
        ax[r, 0].set_title('GT  $t{=}%d$  (max-$Y$)' % tm, fontsize=9)
        ax[r, 1].imshow(f)
        ax[r, 1].set_title('warp baseline  %.2f dB' % psnr(y_np(f), gy), fontsize=9)
        ax[r, 2].imshow(o)
        ax[r, 2].set_title('ours  %.2f dB  (%+.2f)' % (psnr(y_np(o), gy),
                                                      psnr(y_np(o), gy) - psnr(y_np(f), gy)),
                           fontsize=9)
        im = ax[r, 3].imshow(err, cmap='inferno', vmin=0, vmax=vmax)
        ax[r, 3].set_title('|ours $-$ GT|   MAE %.4f' % err.mean(), fontsize=9)
        plt.colorbar(im, ax=ax[r, 3], fraction=0.046).ax.tick_params(labelsize=7)
        for c in range(4):
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, 0].set_ylabel('%s\n%s' % (s, note), fontsize=8)
        print('%s a0=%d  floor %.3f  ours %.3f  (%+.3f)  |d| mean %.3f px'
              % (s, a0, psnr(y_np(f), gy), psnr(y_np(o), gy),
                 psnr(y_np(o), gy) - psnr(y_np(f), gy), float(d.mean())))
    fig.tight_layout()
    fig.savefig(OUT, dpi=200)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
