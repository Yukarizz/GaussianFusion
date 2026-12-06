"""What range does the sub-pixel correction actually use, and what range does it
need?

Three different numbers, often conflated:

  capability   the head outputs tanh(x) * max_shift, so each component is
               bounded by max_shift and the magnitude by sqrt(2) * max_shift
  used         the distribution of |d| the trained head emits
  required     the distribution of |RIFE(out_before, GT)|, the target it was
               trained against, built exactly as train.py builds it
"""
import glob
import os

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from eval_tau import path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr, D
from demo_fusion import load_model


def target_flow(model, pre, vis_gt, ir_gt):
    """Same construction as train.py: RIFE(luma(out_before), max(Yvis,Yir))."""
    with torch.no_grad():
        py = (0.299 * pre[:, 0:1] + 0.587 * pre[:, 1:2] + 0.114 * pre[:, 2:3])
        vy = (0.299 * vis_gt[:, 0:1] + 0.587 * vis_gt[:, 1:2] + 0.114 * vis_gt[:, 2:3])
        gy = torch.maximum(vy, ir_gt[:, 0:1])
        p3 = py.repeat(1, 3, 1, 1).clamp(0, 1)
        g3 = gy.repeat(1, 3, 1, 1).clamp(0, 1)
        t = torch.full((p3.shape[0],), 0.5, device=p3.device, dtype=p3.dtype)
        f01, _ = model.rife(p3, g3, t)
    return f01.float()


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_tri_refine/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-tri-refine.yaml')
    ap.add_argument('--pairs', type=int, default=2)
    ap.add_argument('--out', default='results_viz/refine/flow_range.png')
    args = ap.parse_args()

    m = load_model(args.ckpt, args.config, 'cuda').eval()
    cap = float(m.refine_net.max_shift) if hasattr(m.refine_net, 'max_shift') else 1.0

    P, T, per = [], [], []
    for s in sorted(os.listdir(os.path.join(D, 'visible_Enhance'))):
        n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
        if n < 10:
            continue
        room = n - 9
        for k in range(args.pairs):
            a0 = min(1 + int(round(k * room / max(args.pairs, 1))), n - 9)
            a1, tm = a0 + 8, a0 + 4
            if not (os.path.exists(path(s, 'vis', a1)) and
                    os.path.exists(path(s, 'vis', tm))):
                continue
            v0, v1 = tensor(path(s, 'vis', a0), 'cuda'), tensor(path(s, 'vis', a1), 'cuda')
            i0, i1 = tensor(path(s, 'ir', a0), 'cuda'), tensor(path(s, 'ir', a1), 'cuda')
            vg, ig = tensor(path(s, 'vis', tm), 'cuda'), tensor(path(s, 'ir', tm), 'cuda')
            with torch.inference_mode():
                m.arm_flow_selfsup()
                m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
                d = m._res_pred.float()
                pre = m._pre_refine.float()
            t = target_flow(m, pre, vg, ig)
            dp = d[0].norm(dim=0).cpu().numpy()
            tp = t[0].norm(dim=0).cpu().numpy()
            P.append(dp.ravel())
            T.append(tp.ravel())
            per.append((s, a0, float(np.median(dp)), float(np.quantile(dp, 0.99)),
                        float(dp.max()), float(np.median(tp)),
                        float(np.quantile(tp, 0.99))))

    p = np.concatenate(P)
    t = np.concatenate(T)
    q = [50, 90, 99, 99.9]
    print('capability   max_shift %.2f px per component, magnitude %.2f px'
          % (cap, cap * np.sqrt(2)))
    print('used   ' + '  '.join('p%g %.3f' % (x, np.quantile(p, x / 100)) for x in q)
          + '  max %.3f' % p.max())
    print('target ' + '  '.join('p%g %.3f' % (x, np.quantile(t, x / 100)) for x in q)
          + '  max %.3f' % t.max())
    print('fraction of pixels with |d| > 0.25 / 0.5 / 0.9 / cap: '
          '%.4f / %.4f / %.4f / %.4f'
          % ((p > 0.25).mean(), (p > 0.5).mean(), (p > 0.9).mean(), (p > cap).mean()))
    print('target fraction above 0.5 / 0.9: %.4f / %.4f'
          % ((t > 0.5).mean(), (t > 0.9).mean()))
    med_p = np.array([x[2] for x in per])
    med_t = np.array([x[5] for x in per])
    print('per-clip median |d| mean %.3f  (range %.3f..%.3f)'
          % (med_p.mean(), med_p.min(), med_p.max()))
    print('per-clip median target mean %.3f  (range %.3f..%.3f)'
          % (med_t.mean(), med_t.min(), med_t.max()))
    print('ratio median used/required %.2f' % (med_p.mean() / med_t.mean()))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.0))
    bins = np.logspace(-2.5, 1.2, 90)
    axes[0].hist(np.clip(p, 1e-3, 15), bins=bins, density=True, alpha=0.62,
                 color='#2b7bba', label='used, median %.3f' % np.median(p))
    axes[0].hist(np.clip(t, 1e-3, 15), bins=bins, density=True, alpha=0.45,
                 color='#c0392b', label='target, median %.3f' % np.median(t))
    axes[0].set_xscale('log')
    axes[0].axvline(cap, color='#444', ls='--', lw=1.1)
    axes[0].text(cap, axes[0].get_ylim()[1] * 0.55, ' tanh cap %.1f px' % cap,
                 fontsize=8, color='#444')
    axes[0].set_xlabel('|d| per pixel (px, log)')
    axes[0].set_title('what the head emits vs what it was asked for', fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)

    axes[1].scatter(med_t, med_p, s=18, color='#4a6fa5')
    lim = max(med_t.max(), med_p.max()) * 1.15
    axes[1].plot([0, lim], [0, lim], color='#444', ls='--', lw=1.0)
    axes[1].set_xlim(0, lim); axes[1].set_ylim(0, lim)
    axes[1].set_xlabel('per-pair median of the target flow (px)')
    axes[1].set_ylabel('per-pair median of the emitted flow (px)')
    axes[1].set_title('%d pairs: below the line means it under-shoots' % len(per),
                      fontsize=10)
    axes[1].grid(alpha=0.25, lw=0.6)

    for x, c, lab in ((p, '#2b7bba', 'used'), (t, '#c0392b', 'target')):
        fr = [(x > v).mean() * 100 for v in (0.1, 0.25, 0.5, 1.0, 2.0)]
        axes[2].plot([0.1, 0.25, 0.5, 1.0, 2.0], fr, 'o-', color=c, label=lab)
    axes[2].set_xscale('log')
    axes[2].axvline(cap, color='#444', ls='--', lw=1.1)
    axes[2].set_xlabel('threshold on |d| (px)')
    axes[2].set_ylabel('percent of pixels above')
    axes[2].set_title('how much of the field needs more than a threshold', fontsize=10)
    axes[2].legend(fontsize=8, frameon=False)
    axes[2].grid(alpha=0.25, lw=0.6)

    fig.suptitle('Correction range: capability %.2f px (magnitude %.2f), used median '
                 '%.3f px, required median %.3f px' % (cap, cap * np.sqrt(2),
                                                       np.median(p), np.median(t)),
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print('saved', args.out)


if __name__ == '__main__':
    main()
