"""Separate what the gate does from what the retrained head does.

Comparing two checkpoints confounds three changes (new weights, the gate, the
extra input channel). This runs ONE checkpoint in three states on the same pair:

  no correction      the output before the refine stage
  ungated            the head's displacement applied everywhere (gate forced 1)
  gated              the head's displacement faded out where the cycle is clean

so the difference between the last two is the gate alone.
"""
import argparse
import os
import sys

sys.path.insert(0, '.')
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from demo_fusion import load_model
from eval_tau import arr, path, maxy_y, y_np, psnr

to_t = T.ToTensor()


def np_img(x):
    return x[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default='0118_1803')
    ap.add_argument('--a0', type=int, default=297)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--ckpt', default='save/run_tri_fbcons/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-fbcons.yaml')
    ap.add_argument('--out', default='')
    ap.add_argument('--gain', type=float, default=6.0)
    args = ap.parse_args()

    dev = 'cuda'
    m = load_model(args.ckpt, args.config, dev).eval()
    s, a0 = args.scene, args.a0
    a1, tm = a0 + args.gap, a0 + args.gap // 2
    tau = (tm - a0) / float(a1 - a0)

    def tp(mod, i):
        return to_t(Image.open(path(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

    v0, v1, i0, i1 = tp('vis', a0), tp('vis', a1), tp('ir', a0), tp('ir', a1)
    with torch.inference_mode():
        gated_img = np_img(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau))
        base_img = np_img(m._pre_refine.float().clamp(0, 1))
        conf = m._fb['conf'][0, 0].detach().cpu().numpy()
        gate_map = m._fb_gate[0, 0].detach().cpu().numpy()
        dres_gated = m._res_pred[0].norm(dim=0).detach().cpu().numpy()
        f01, _ = m.rife(v0, v1, torch.full((1,), tau, device=dev))
        mag = (tau * f01).norm(dim=1)[0].cpu().numpy()
        occ = m._fb['occl_vis'][0, 0].detach().cpu().numpy()

        # force the gate open: (1.02 - conf) / 0.01 >= 2 for every conf <= 1
        m.fb_gate_lo, m.fb_gate_hi = 1.01, 1.02
        open_img = np_img(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau))
        dres_open = m._res_pred[0].norm(dim=0).detach().cpu().numpy()
        m.fb_gate_lo, m.fb_gate_hi = 0.62, 0.90

    g = maxy_y(arr(path(s, 'vis', tm)), arr(path(s, 'ir', tm)))
    msk = mag >= float(np.quantile(mag, 0.75))
    imgs = dict(base=base_img, open=open_img, gated=gated_img)
    st = {}
    for k, im in imgs.items():
        e = np.abs(y_np(im) - g)
        st[k] = dict(psnr=psnr(y_np(im), g), mot=psnr(y_np(im)[msk], g[msk]),
                     mae=e.mean())

    fig, ax = plt.subplots(2, 3, figsize=(19.5, 8.4))
    fig.suptitle('%s  a0=%d  tm=%d  tau=%.2f  gap=%d    |tau*f01| %.2f px    '
                 'conf %.3f   occlusion(e>1px) %.0f%%   gate %.3f (shut %.0f%%)'
                 % (s, a0, tm, tau, args.gap, mag.mean(), conf.mean(),
                    100 * (occ > 0.5).mean(), gate_map.mean(),
                    100 * (gate_map <= 0).mean()),
                 fontsize=12.5, y=0.985)
    ax = ax.ravel()

    order = (('base', 'no correction  (output entering the refine stage)'),
             ('open', 'UNGATED  head displacement applied everywhere'),
             ('gated', 'GATED  faded out where the cycle is clean'))
    for i, (k, name) in enumerate(order):
        ax[i].imshow(imgs[k])
        ax[i].set_title('%s\nPSNR %.3f   motion %.3f   MAE %.4f'
                        % (name, st[k]['psnr'], st[k]['mot'], st[k]['mae']),
                        fontsize=11)

    im = ax[3].imshow(conf, cmap='magma', vmin=0, vmax=1)
    ax[3].set_title('cycle confidence  exp(-e/sigma)\nmean %.3f   median %.3f'
                    % (conf.mean(), np.median(conf)), fontsize=11)
    plt.colorbar(im, ax=ax[3], fraction=0.046)

    im = ax[4].imshow(gate_map, cmap='gray', vmin=0, vmax=1)
    ax[4].set_title('gate  clamp((0.90 - conf)/0.28)\nmean %.3f   shut %.0f%%   '
                    'open %.0f%%' % (gate_map.mean(), 100 * (gate_map <= 0).mean(),
                                     100 * (gate_map >= 1).mean()), fontsize=11)
    plt.colorbar(im, ax=ax[4], fraction=0.046)

    vmax = float(np.percentile(dres_open, 99))
    im = ax[5].imshow(dres_open, cmap='inferno', vmin=0, vmax=vmax)
    ax[5].contour(gate_map, levels=[0.5], colors='w', linewidths=0.6)
    ax[5].set_title('|d_res| px (white line = gate 0.5)\nraw mean %.4f p99 %.4f '
                    'max %.4f   after gate %.4f'
                    % (dres_open.mean(), vmax, dres_open.max(), dres_gated.mean()),
                    fontsize=11)
    plt.colorbar(im, ax=ax[5], fraction=0.046)

    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = args.out or os.path.join('results_viz/fb', 'gate_%s_a%04d.png' % (s, a0))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=115)
    print('saved', out)
    print('%s a0=%d  no-corr %.3f/%.3f  ungated %.3f/%.3f (%+.3f)  gated '
          '%.3f/%.3f (%+.3f)  gate %.3f  |d_res| %.4f->%.4f'
          % (s, a0, st['base']['psnr'], st['base']['mot'],
             st['open']['psnr'], st['open']['mot'],
             st['open']['psnr'] - st['base']['psnr'],
             st['gated']['psnr'], st['gated']['mot'],
             st['gated']['psnr'] - st['base']['psnr'],
             gate_map.mean(), dres_open.mean(), dres_gated.mean()))


def overlay_r(d):
    return np.clip((d - 0.02) / 0.08, 0, 1)


def overlay_g(d):
    return np.clip(1.0 - np.abs(d - 0.05) / 0.05, 0, 1) * 0.35


def overlay_b(d):
    return np.clip(1.0 - d / 0.05, 0, 1) * 0.3


if __name__ == '__main__':
    main()
