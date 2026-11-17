"""0117_1620, the smoke clip: where exactly does the visible-light flow break?

Two flows from two independent RIFE passes are scored against the REAL tau frame of
each modality.  Panels 5 and 6 share one colour scale, so the brightness difference
between them is the claim itself.  Panel 7 says which modality owns each pixel.
"""
import os
import sys
import glob
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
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


def main(scene, ckpt, cfg):
    dev = 'cuda'
    model = load_model(ckpt, cfg, dev).eval()
    model.arm_flow_selfsup()
    os.makedirs(OUT, exist_ok=True)

    fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', scene, '*.png')))
    n = len(fs)
    best = None
    for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
        a0 = max(1, int(n * frac) - GAP // 2)
        a1, tm = a0 + GAP, a0 + GAP // 2
        if a1 >= n - 1:
            continue
        tau = (tm - a0) / float(a1 - a0)
        v0, v1 = tensor(p(scene, 'vis', a0), dev), tensor(p(scene, 'vis', a1), dev)
        i0, i1 = tensor(p(scene, 'ir', a0), dev), tensor(p(scene, 'ir', a1), dev)
        with torch.inference_mode():
            t1 = torch.full((1,), tau, device=dev)
            f01v, f10v, mkv, imv = model.rife(v0, v1, t1,
                                              return_mask=True, return_image=True)
            f01i, f10i = model.rife(i0, i1, t1)
            tt = torch.full((1, 1, 1, 1), tau, device=dev)
            wv = flow_warp(v0, -(tt * f01v))
            wi = flow_warp(i0, -(tt * f01i))
            dd = (tt * f01v - tt * f01i).norm(dim=1)[0].cpu().numpy()
        vmid, imid = arr(p(scene, 'vis', tm)), arr(p(scene, 'ir', tm))
        yv, yi = yy(vmid), yy(imid)
        ev = np.abs(yy(npi(wv)) - yv) / (yv.std() + EPS)
        ei = np.abs(yy(npi(wi)) - yi) / (yi.std() + EPS)
        s = (ev > 1.5 * ei).mean()
        if best is None or s > best[0]:
            best = (s, a0, tau, npi(wv), npi(wi), ev, ei, dd, vmid, imid, mkv)
    fv, a0, tau, wvn, win, ev, ei, dd, vmid, imid, mkv = best

    g = np.percentile(np.concatenate([ev.ravel(), ei.ravel()]), 97) + EPS
    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2), facecolor='#0f1115')
    fig.suptitle('%s  |  tau=%.2f  anchor %d->%d  |  two RIFE passes, scored '
                 'against the real middle frame' % (scene, tau, a0, a0 + GAP),
                 color='#e8eaed', fontsize=12)

    def show(a, k, t, cmap=None, vmin=None, vmax=None):
        im = ax.flat[k].imshow(a, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.flat[k].set_title(t, color='#e8eaed', fontsize=9.5, pad=4)
        ax.flat[k].set_xticks([]); ax.flat[k].set_yticks([])
        return im

    show(vmid, 0, 'visible middle frame (ground truth)')
    show(imid, 1, 'infrared middle frame (ground truth)')
    show(wvn, 2, 'visible warped by its own flow   | mean |err| = %.3f' % ev.mean())
    show(win, 3, 'infrared warped by its own flow  | mean |err| = %.3f' % ei.mean())

    im = show(np.clip(ev / g, 0, 1), 4, 'visible flow error (same scale)',
              cmap='inferno', vmin=0, vmax=1)
    show(np.clip(ei / g, 0, 1), 5, 'infrared flow error (same scale)',
         cmap='inferno', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax.flat[4], fraction=0.035, pad=0.01).ax.tick_params(
        colors='#9aa0a8', labelsize=7)
    plt.colorbar(im, ax=ax.flat[5], fraction=0.035, pad=0.01).ax.tick_params(
        colors='#9aa0a8', labelsize=7)

    own = np.zeros(ev.shape + (3,), np.float32)
    own[...] = 0.16
    mv = ev > 1.5 * ei
    mi = ei > 1.5 * ev
    own[mv] = [0.95, 0.32, 0.30]
    own[mi] = [0.34, 0.62, 0.98]
    ax.flat[6].imshow(own)
    ax.flat[6].set_title('red: visible worse (%.1f%%)   blue: infrared worse (%.1f%%)'
                         % (100 * mv.mean(), 100 * mi.mean()),
                         color='#e8eaed', fontsize=9.5, pad=4)
    ax.flat[6].set_xticks([]); ax.flat[6].set_yticks([])

    im = ax.flat[7].imshow(dd, cmap='magma',
                           vmin=0, vmax=np.percentile(dd, 99) + EPS)
    ax.flat[7].set_title('disagreement |f_vis - f_ir| at tau   | median %.2f px, '
                         'p95 %.2f px' % (np.median(dd), np.percentile(dd, 95)),
                         color='#e8eaed', fontsize=9.5, pad=4)
    ax.flat[7].set_xticks([]); ax.flat[7].set_yticks([])
    plt.colorbar(im, ax=ax.flat[7], fraction=0.035, pad=0.01).ax.tick_params(
        colors='#9aa0a8', labelsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    q = os.path.join(OUT, '%s_flows.png' % scene)
    fig.savefig(q, dpi=112, facecolor='#0f1115')
    print('saved', q)
    print('tau %.2f  ev %.3f  ei %.3f  ratio %.2f  fv %.3f  med_d %.2f'
          % (tau, ev.mean(), ei.mean(), ev.mean() / (ei.mean() + EPS),
             fv, np.median(dd)))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '0117_1620',
         'save/run_base2/epoch_3.pth',
         'configs/train/train-m3svd-base2.yaml')
