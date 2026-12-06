"""What can a column say about motion?  Blend our nine sub-frame outputs.

Our model interpolates between one anchor pair at any tau; the figure only ever
shows tau = 1/2, which is exactly the frame a reader cannot tell apart from a
frozen one.  This runs the same pair at tau = 0.1 ... 0.9 and blends the nine
synthesized frames, so the column shows the *trajectory* the model produced
rather than one instant of it.

Three blendings, because they say different things:

  mean    long exposure.  A moving surface becomes a streak whose length is the
          displacement the model actually synthesised, a static surface stays
          sharp.  Read it as: the model really moves things, and only things
          that move.
  code    time coded.  Frame k is tinted by its tau on a cyclic ramp and the
          tinted frames are composited with a decaying weight, so a moving edge
          becomes a fan running from tau=0.1 (blue) to tau=0.9 (red), and the
          order of the fan is the direction of motion.
  max     per-pixel maximum: the motion envelope, no streak, no direction.

Every frame is produced by the same checkpoint on the same anchor pair, with
nothing but tau changing -- no ground-truth frame is read anywhere.

Writes a contact sheet for eyeballing and a pickle the layout script can drop
into the figure as one extra column.

  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/blend_tau_sweep.py
"""
import argparse
import os
import pickle
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from demo_fusion import load_model
from eval_tau import arr, maxy_y, path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()
CACHE = 'results_viz/paper/lc_final.pkl'
OUT_PKL = 'results_viz/paper/blend_tau.pkl'


def taper(n, lo=0.55, hi=1.0):
    """Weight falloff for the composited code variant (older frame = fainter)."""
    return np.linspace(hi, lo, n)


def build(m, rows, dev, taus):
    out = {}
    for d in rows:
        s = {'bus': '1230_1154', 'smoke': '0118_1803',
             'night crowd': '0115_1834'}[d['note']]
        t = d['t']
        a0, a1 = t - 4, t + 4

        def tp(mod, i):
            sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
            return to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

        v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)
        frames = []
        with torch.inference_mode():
            for tau in taus:
                o = m(v0, i0, v1, i1, scale=(1.0, 1.0),
                      tau=torch.full((1,), float(tau), device=dev))
                frames.append(o[0].permute(1, 2, 0).float().cpu().numpy().clip(0, 1))
        F = np.stack(frames)                       # [K,H,W,3]

        mean = F.mean(0)

        # time-coded: tint by tau, composite newest last with a decaying weight
        cmap = plt.get_cmap('turbo')
        acc = None
        w = taper(len(taus))
        for k in range(len(taus)):
            c = np.array(cmap(k / max(len(taus) - 1, 1))[:3], dtype=np.float32)
            lum = (0.299 * F[k][..., 0] + 0.587 * F[k][..., 1] + 0.114 * F[k][..., 2])
            layer = (c[None, None, :] * lum[..., None]) * w[k]
            acc = layer if acc is None else acc * 0.72 + layer * 0.72
        code = acc / max(acc.max(), 1e-6)

        mx = F.max(0)
        out[d['note']] = dict(mean=mean, code=code, max=mx, frames=F)
        print('%-12s t=%d  %d frames  tau=%.2f..%.2f' % (d['note'], t, len(taus),
                                                         taus[0], taus[-1]), flush=True)
    return out


def sheet(res, rows, out_png):
    names = ['ours(tau=.5)', 'mean', 'code', 'max']
    fig, axes = plt.subplots(2 * len(rows), len(names),
                             figsize=(2.6 * len(names), 2.05 * 2 * len(rows)))
    for i, d in enumerate(rows):
        y0, x0, h, w = d['box']
        for j, nm in enumerate(names):
            img = d['rgb']['ours'] if j == 0 else res[d['note']][nm]
            img = np.asarray(img).astype(np.float32) / (255.0 if img.dtype == np.uint8 else 1.0)
            for r, crop in ((0, False), (1, True)):
                ax = axes[2 * i + r, j]
                im = img if not crop else img[y0:y0 + h, x0:x0 + w]
                ax.imshow(np.clip(im, 0, 1), interpolation='nearest')
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0 and r == 0:
                    ax.set_title(nm, fontsize=8)
                if j == 0 and r == 0:
                    ax.set_ylabel('%s\nt=%d' % (d['note'], d['t']), fontsize=7.5)
    fig.suptitle('tau sweep 0.1..0.9 on one anchor pair, blended  '
                 '(top: full frame, bottom: the boxed window)', fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    print('wrote', out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_fresfused/epoch_30.pth')
    ap.add_argument('--cfg',
                    default='configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml')
    ap.add_argument('--cache', default=CACHE)
    ap.add_argument('--out-pkl', default=OUT_PKL)
    ap.add_argument('--sheet', default='results_viz/paper/blend_tau_sheet.png')
    ap.add_argument('--taus', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    taus = [float(v) for v in args.taus.split(',')]
    rows = pickle.load(open(args.cache, 'rb'))
    dev = args.device
    m = load_model(args.ckpt, args.cfg, dev).eval()
    res = build(m, rows, dev, taus)
    os.makedirs(os.path.dirname(args.out_pkl), exist_ok=True)
    with open(args.out_pkl, 'wb') as f:
        pickle.dump(res, f)
    print('cached', args.out_pkl)
    sheet(res, rows, args.sheet)


if __name__ == '__main__':
    main()
