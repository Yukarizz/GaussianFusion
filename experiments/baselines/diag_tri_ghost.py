"""Where the doubling in the `baseline` column comes from.

`_warp_base` is assigned *after* BFF-T (`tri.fuse`), not right after max-Y, so
it is not the plain fused warp.  This script recomputes the same pair with the
depth-ordered stack switched off and compares:

    wv / wi          the warped averages, exactly what the fusors are handed
    max'Y'(wv,wi)    the naive rule on that pair
    base (tri on)    what the figure plots as `baseline`
    base (tri off)   the same thing one stage earlier
    ours             the model output

Sharpness is reported both raw and divided by contrast squared, because the
fusors get an affine fit to the target (lsq) and that changes contrast, which
changes a Laplacian variance on its own.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/diag_tri_ghost.py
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
from scipy import ndimage as ndi

from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np
from models.gaussian_fusion import flow_warp
from baselines_m3svd import build

to_t = T.ToTensor()


def lsq_fit(y, g):
    a = np.stack([y.ravel(), np.ones(y.size)], 1)
    sol, *_ = np.linalg.lstsq(a, g.ravel().astype(np.float64), rcond=None)
    return np.clip(y * sol[0] + sol[1], 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--scene', default='1230_1154')
    ap.add_argument('--t', type=int, default=334)
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--box', default='292,125,62,178')
    ap.add_argument('--out', default='results_viz/paper/tri_ghost.png')
    args = ap.parse_args()

    dev = 'cuda'
    y0, x0, h, w = (int(v) for v in args.box.split(','))
    a0, a1 = args.t - args.gap // 2, args.t + args.gap // 2
    tau = 0.5

    m = load_model(args.ckpt, args.cfg, dev).eval()
    ld = lambda mod, i: to_t(Image.open(dpath(args.scene, mod, i))
                             .convert('RGB')).unsqueeze(0).to(dev)
    v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
    tt = torch.full((1, 1, 1, 1), tau, device=dev)

    with torch.inference_mode():
        f01, f10 = m.rife(v0, v1, torch.full((1,), tau, device=dev))
        g01, g10 = m.rife(i0, i1, torch.full((1,), tau, device=dev))
        w0 = y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        w1 = y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        j0 = flow_warp(i0, -tt * g01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        j1 = flow_warp(i1, -((1 - tt) * g10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

        m.arm_flow_selfsup()
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        base_on = m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()

        # m.tri = None would make forward rebuild the module from scratch (it is
        # created lazily), so switch the branch off through its own flag instead
        m.tri_module = False              # drop only the depth-ordered stack
        m.arm_flow_selfsup()
        m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        base_off = m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        m.tri_module = True
        # the fused base is not max-Y either: unc_route replaces "the brighter
        # modality wins" with a learned per-pixel router that may pick the other
        # endpoint, and a picked pixel arrives with the other endpoint's
        # registration error.  Switch that off too and the base collapses to
        # plain max-Y, which is the control.
        m.unc_route = False
        m.tri_module = False
        m.arm_flow_selfsup()
        m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        base_plain = m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        m.unc_route = True
        m.tri_module = True

    wv = 0.5 * (w0 + w1)
    wi = y_np(0.5 * (j0 + j1))
    mx = np.maximum(wv, wi)
    ours = y_np(out[0].permute(1, 2, 0).float().cpu().numpy())
    g = np.maximum(y_np(arr(dpath(args.scene, 'vis', args.t))),
                   y_np(arr(dpath(args.scene, 'ir', args.t))))

    cr = lambda a: a[y0:y0 + h, x0:x0 + w]
    pan = {'wv (fusor input, vis)': wv, "max'Y'(wv,wi)": mx,
           'baseline: base (BFF-T on)': y_np(base_on),
           'base, BFF-T off': y_np(base_off),
           'base, router off too': y_np(base_plain),
           'CDDFuse+lsq': lsq_fit(np.clip(build('cddfuse', dev)(wv, wi), 0, 1), g),
           'EMMA+lsq': lsq_fit(np.clip(build('emma', dev)(wv, wi), 0, 1), g),
           'ours': ours, 'GT (target)': g}

    print('%-28s %8s %10s %10s %8s' % ('panel', 'std', 'lap-var', 'lap/std^2', 'PSNR'))
    print('-' * 70)
    for k, v in pan.items():
        c = cr(v)
        lap = 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]
        sd = c.std()
        ps = 10 * np.log10(1.0 / max(((c - cr(g)) ** 2).mean(), 1e-12))
        print('%-28s %8.4f %10.5f %10.3f %8.3f'
              % (k, sd, lap.var(), lap.var() / max(sd ** 4, 1e-9), ps))

    # ghost offset: the shift that best aligns baseline with the naive rule
    def ncc(a, b):
        a, b = a - a.mean(), b - b.mean()
        return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))

    for nm, vv in (('BFF-T off', base_off), ('router off too', base_plain),
                   ('baseline', base_on)):
        A2 = cr(y_np(vv))
        def ncc2(a, b):
            a, b = a - a.mean(), b - b.mean()
            return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))
        lap = lambda c: (4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1]
                         - c[1:-1, :-2] - c[1:-1, 2:])
        print('%-18s ncc(base, plain maxY) %.4f   mean|diff| %.4f'
              % (nm, ncc2(A2, cr(mx)), np.abs(A2 - cr(mx)).mean()))
    A, B = cr(y_np(base_on)), cr(mx)
    best, bs = (0, 0), -2
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            b = B[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            a = A[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
            c = ncc(a, b)
            if c > bs:
                bs, best = c, (dy, dx)
    print('\nbaseline vs max-Y best alignment shift (dy,dx) = %s, ncc %.3f' % (best, bs))

    keys = ['GT (target)', 'wv (fusor input, vis)', "max'Y'(wv,wi)",
            'base, BFF-T off', 'base, router off too',
            'baseline: base (BFF-T on)', 'CDDFuse+lsq', 'ours']
    fig, axs = plt.subplots(2, 4, figsize=(11.2, 4.6))
    for j, k in enumerate(keys):
        ax = axs[j // 4, j % 4]
        ax.imshow(cr(pan[k]), cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
        ax.set_title(k, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=300)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
