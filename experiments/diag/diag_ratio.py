"""Decisive test: after warping with the cleanest available geometry, what is left?

Under the layered model
    I_vis = J . t + A(1-t),     I_ir ~ J
warping the visible anchor with infrared's flow should remove the geometric term,
leaving a purely multiplicative, spatially smooth ratio field

    r(x) = v_mid(x) / warp(v0, f_ir)(x)  ~  t(tau)/t(0)

Transmission of a volumetric medium is continuous, so log r must be SMOOTH.  A
geometric residual would instead be edge-sharp (double contours, displaced
boundaries).  The control is r_vv, built from the visible flow: if visible's flow is
partly wrong, r_vv must be measurably less smooth than r_iv.

Reported statistic: local coefficient of variation of log r over 9x9 windows.
"""
import os
import sys
import glob
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model                      # noqa: E402
from models.gaussian_fusion import flow_warp            # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
OUT = os.path.join(GF, 'results_viz/xmod')
GAP = 8
EPS = 1e-6
to_t = T.ToTensor()


def p(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def tensor(pt, dev):
    return to_t(Image.open(pt).convert('RGB')).unsqueeze(0).to(dev)


def arr(pt):
    return np.asarray(Image.open(pt).convert('RGB'), dtype=np.float32) / 255.


def yy(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def npi(x):
    return x.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)


def local_cv(a, s=9):
    m = uniform_filter(a, s)
    m2 = uniform_filter(a * a, s)
    sd = np.sqrt(np.maximum(m2 - m * m, 0.0))
    return sd / (np.abs(m) + EPS)


def main(scene, ckpt, cfg):
    dev = 'cuda'
    model = load_model(ckpt, cfg, dev).eval()
    model.arm_flow_selfsup()
    fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', scene, '*.png')))
    n = len(fs)

    rows = []
    for frac in (0.2, 0.35, 0.5, 0.65, 0.8):
        a0 = max(1, int(n * frac) - GAP // 2)
        a1, tm = a0 + GAP, a0 + GAP // 2
        if a1 >= n - 1:
            continue
        tau = (tm - a0) / float(a1 - a0)
        v0, v1 = tensor(p(scene, 'vis', a0), dev), tensor(p(scene, 'vis', a1), dev)
        i0, i1 = tensor(p(scene, 'ir', a0), dev), tensor(p(scene, 'ir', a1), dev)
        with torch.inference_mode():
            t1 = torch.full((1,), tau, device=dev)
            f01v, _, _, _ = model.rife(v0, v1, t1,
                                       return_mask=True, return_image=True)
            f01i, _ = model.rife(i0, i1, t1)
            tt = torch.full((1, 1, 1, 1), tau, device=dev)
            wvv = npi(flow_warp(v0, -(tt * f01v)))
            wiv = npi(flow_warp(v0, -(tt * f01i)))
            wii = npi(flow_warp(i0, -(tt * f01i)))
        vmid, imid = arr(p(scene, 'vis', tm)), arr(p(scene, 'ir', tm))
        yv, yi = yy(vmid), yy(imid)
        ev = np.abs(yy(wvv) - yv) / (yv.std() + EPS)
        ei = np.abs(yy(wii) - yi) / (yi.std() + EPS)
        m = ev > 1.5 * ei
        if m.mean() < 0.05:
            continue

        lr_iv = np.log((yv + 0.02) / (yy(wiv) + 0.02))
        lr_vv = np.log((yv + 0.02) / (yy(wvv) + 0.02))
        cv_iv = float(np.median(local_cv(lr_iv)[m]))
        cv_vv = float(np.median(local_cv(lr_vv)[m]))
        rows.append((a0, tau, cv_iv, cv_vv, lr_iv, lr_vv, vmid, wiv, wvv, m,
                     float(ev[m].mean())))
        print('a0=%-4d tau=%.2f  cv(log r | ir flow) %.4f   '
              'cv(log r | vis flow) %.4f   ratio %.2f'
              % (a0, tau, cv_iv, cv_vv, cv_iv / (cv_vv + EPS)))

    if not rows:
        print('no pair had a visible-fail region')
        return

    cvi = np.mean([r[2] for r in rows])
    cvv = np.mean([r[3] for r in rows])
    print('\nmean cv   infrared flow %.4f   visible flow %.4f   ratio %.2f'
          % (cvi, cvv, cvi / (cvv + EPS)))
    print('lower cv = the leftover is a smoother multiplicative field = medium, '
          'not geometry')

    (a0, tau, cvi0, cvv0, lr_iv, lr_vv, vmid, wiv, wvv,
     m, evm) = rows[len(rows) // 2]
    fig, ax = plt.subplots(2, 3, figsize=(17, 8.6), facecolor='#0f1115')
    fig.suptitle('%s  tau=%.2f  |  after the best geometry, what remains is a smooth '
                 'ratio field' % (scene, tau), color='#e8eaed', fontsize=12)

    def show(a, k, t, cmap=None, vmin=None, vmax=None):
        im = ax.flat[k].imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.flat[k].set_title(t, color='#e8eaed', fontsize=9.5, pad=4)
        ax.flat[k].set_xticks([]); ax.flat[k].set_yticks([])
        return im

    show(vmid, 0, 'visible middle frame (ground truth), mean |err| = %.3f' % evm)
    show(wiv, 1, 'visible anchor warped by INFRARED flow')
    show(wvv, 2, 'visible anchor warped by its OWN flow')

    g = np.percentile(np.abs(np.concatenate([lr_iv.ravel(), lr_vv.ravel()])), 98) + EPS
    im = show(lr_iv, 3, 'log r, infrared flow   | local cv %.3f' % cvi0,
              cmap='coolwarm', vmin=-g, vmax=g)
    plt.colorbar(im, ax=ax.flat[3], fraction=0.035, pad=0.01).ax.tick_params(
        colors='#9aa0a8', labelsize=7)
    im = show(lr_vv, 4, 'log r, own visible flow   | local cv %.3f' % cvv0,
              cmap='coolwarm', vmin=-g, vmax=g)
    plt.colorbar(im, ax=ax.flat[4], fraction=0.035, pad=0.01).ax.tick_params(
        colors='#9aa0a8', labelsize=7)

    ax.flat[5].barh(['infrared flow', 'visible flow'], [cvi0, cvv0],
                    color=['#5aa9ff', '#ff7a45'])
    ax.flat[5].set_title('smoothness of the leftover (lower = more medium-like)',
                         color='#e8eaed', fontsize=9.5, pad=4)
    ax.flat[5].tick_params(colors='#9aa0a8', labelsize=9)
    for sp in ax.flat[5].spines.values():
        sp.set_color('#3a3f47')
    ax.flat[5].set_facecolor('#161a20')

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    q = os.path.join(OUT, '%s_ratio.png' % scene)
    fig.savefig(q, dpi=110, facecolor='#0f1115')
    print('saved', q)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '0117_1620',
         'save/run_base2/epoch_3.pth',
         'configs/train/train-m3svd-base2.yaml')
