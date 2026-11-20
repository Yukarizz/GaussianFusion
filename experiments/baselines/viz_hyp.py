"""Where the hyperbolic geometry actually sits in this frame.

Panels (2 rows x 4):
  base output | candidate A |d| | candidate N |d| | geodesic gap d_H(A, N)
  anchor weight w | gate | applied |d| | conformal gain 2/(1 - r^2/s^2)

plus a Poincare-disk scatter of the displacement vectors themselves, so the
"all of it lives inside the ball" claim is visible rather than asserted.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/viz_hyp.py \
        --scene 1230_1154 --a0 353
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
OUT = 'results_viz/hyp'


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def heat(ax, a, title, vmax=None, cmap='inferno', vmin=0.0, unit='px'):
    vmax = float(np.quantile(a, 0.995)) if vmax is None else vmax
    vmax = max(vmax, 1e-6)
    im = ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title('%s\nmean %.4f  p99 %.4f  max %.4f %s'
                 % (title, a.mean(), np.quantile(a, 0.99), a.max(), unit), fontsize=9)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=7)
    return vmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--a0', type=int, default=353)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--ckpt', default='save/run_tri_hyp/best.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp.yaml')
    ap.add_argument('--tau', type=float, default=0.5)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = 'cuda'
    s, a0, a1 = args.scene, args.a0, args.a0 + args.gap
    tm = a0 + args.gap // 2

    def tp(mod, i):
        sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
        return to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

    m = load_model(args.ckpt, args.cfg, dev).eval()
    v0, v1, i0, i1 = tp('vis', a0), tp('vis', a1), tp('ir', a0), tp('ir', a1)
    with torch.inference_mode():
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=args.tau)
        rn = m.refine_net
        R = float(rn.radius)
        p_a = rn._p_a[0].float().cpu().numpy()
        p_n = rn._p_n[0].float().cpu().numpy()
        p_raw = rn._p_raw[0].float().cpu().numpy()
        p_app = m._res_pred[0].float().cpu().numpy()
        w = rn._mid_w[0, 0].float().cpu().numpy()
        gate = m._fb_gate[0, 0].float().cpu().numpy()
        base = m._pre_refine.float()

    def mag(p):
        return np.linalg.norm(p, axis=0)

    # geodesic distance between the two candidates, per pixel (ball formula)
    def geo(a, b, s):
        aa = (a * a).sum(0); bb = (b * b).sum(0); ab = (a * b).sum(0)
        c = 1.0 / (s * s)
        num = np.linalg.norm((1 + 2 * c * ab + c * bb)[None] * a
                             + (1 - c * aa)[None] * b, axis=0)
        den = np.abs(1 + 2 * c * ab + c * c * aa * bb)
        x = np.clip(num / np.maximum(den, 1e-9) / s, 0, 1 - 1e-4)
        return 2 * s * np.arctanh(x)

    gap = geo(p_a, p_n, R)
    r = mag(p_raw) / R
    gain = 2.0 / np.maximum(1.0 - r ** 2, 1e-4)     # conformal factor / 2

    gt = np.stack([maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))] * 3, -1)
    yo = y_np(np_img(out))
    p_out = psnr(yo, y_np(gt))

    fig, ax = plt.subplots(2, 4, figsize=(18.5, 8.6))
    ax[0, 0].imshow(np_img(out))
    ax[0, 0].set_xticks([]); ax[0, 0].set_yticks([])
    ax[0, 0].set_title('%s a0=%d (frames %d/%d)  t=%d\nPSNR %.3f  (GT = maxY)'
                       % (s, a0, a0, a1, tm, p_out), fontsize=10)
    v1_ = heat(ax[0, 1], mag(p_a), 'candidate A  |p_A|   (agrees with anchor 0)')
    heat(ax[0, 2], mag(p_n), 'candidate N  |p_N|   (agrees with anchor N)', vmax=v1_)
    heat(ax[0, 3], gap, 'geodesic gap  d_H(p_A, p_N)\nthe cycle that fusion closes',
         vmax=max(float(np.quantile(gap, 0.995)), 1e-3))
    heat(ax[1, 0], w, 'anchor weight w (Einstein midpoint)\n[A weight, N = 1-w]',
         vmax=0.8, cmap='coolwarm', vmin=0.0, unit='')
    heat(ax[1, 1], gate, 'forward-backward gate\n(fraction of the geodesic budget)',
         vmax=1.0, cmap='viridis', vmin=0.0, unit='')
    heat(ax[1, 2], mag(p_app), 'applied  |d| = gate * (geodesic walk)')
    heat(ax[1, 3], gain, 'conformal gain  2/(1 - (r/R)^2)\nresolution the metric adds',
         cmap='magma', unit='x')
    fig.suptitle('hyperbolic refiner, radius %.1f px: everything it predicts is a '
                 'point of the ball, and the metric stretches where the '
                 'displacement is large' % R, fontsize=12)
    fig.tight_layout()
    f1 = os.path.join(OUT, 'hyp_%s_a%04d.png' % (s, a0))
    fig.savefig(f1, dpi=115)
    print('wrote', f1)

    # ---- Poincare disk: the vectors themselves, in ball coordinates ----------
    H, W = mag(p_a).shape
    n = 6000
    idx = np.random.RandomState(0).choice(H * W, size=min(n, H * W), replace=False)
    fig2, axs = plt.subplots(1, 2, figsize=(11.5, 5.8))
    for k, (p, name) in enumerate(((p_a, 'candidate A'), (p_n, 'candidate N'))):
        xs = p.reshape(2, -1)[0, idx]
        ys = p.reshape(2, -1)[1, idx]
        c = np.hypot(xs, ys)
        sc = axs[k].scatter(xs, ys, c=c, s=1.4, cmap='inferno',
                            vmin=0, vmax=max(R * 0.5, 1e-3), alpha=0.55, lw=0)
        th = np.linspace(0, 2 * np.pi, 200)
        axs[k].plot(R * np.cos(th), R * np.sin(th), 'k-', lw=1.0)
        axs[k].axhline(0, color='grey', lw=0.4); axs[k].axvline(0, color='grey', lw=0.4)
        axs[k].set_aspect('equal')
        axs[k].set_xlim(-R * 1.05, R * 1.05); axs[k].set_ylim(-R * 1.05, R * 1.05)
        axs[k].set_title('%s: %d pixels, |p| max %.3f px\ncircle = the boundary '
                         '(|p| = R = %.1f), never reached'
                         % (name, len(idx), c.max(), R), fontsize=9)
        axs[k].set_xlabel('dx (px)'); axs[k].set_ylabel('dy (px)')
        plt.colorbar(sc, ax=axs[k], fraction=0.046).ax.tick_params(labelsize=7)
    fig2.tight_layout()
    f2 = os.path.join(OUT, 'hypdisk_%s_a%04d.png' % (s, a0))
    fig2.savefig(f2, dpi=120)
    print('wrote', f2)
    print('  |p_A| max %.4f  |p_N| max %.4f  gap median %.4f  gate mean %.3f'
          % (mag(p_a).max(), mag(p_n).max(), np.median(gap), gate.mean()))


if __name__ == '__main__':
    main()
