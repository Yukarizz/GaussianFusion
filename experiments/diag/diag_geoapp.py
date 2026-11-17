"""Is the visible-light residual geometry or appearance?

Two independent tests, same mask (where visible flow is worse than infrared's).

  A. local shift search.  If a +/-R pixel translation can explain the residual, the
     error is geometric and a better flow would fix it.  If not, a better flow has
     nothing to grab: the texture itself does not survive the move.

  B. band decomposition.  Low-frequency residual = misplaced structure (geometry).
     High-frequency residual = texture that does not travel (appearance).

Infrared's own error on the same pixels is printed as the floor: it is what geometry
looks like when it is correct.
"""
import os
import sys
import glob
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from scipy.ndimage import gaussian_filter

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)
from demo_fusion import load_model                     # noqa: E402
from models.gaussian_fusion import flow_warp           # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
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


def best_shift(est, ref, R):
    best = np.abs(est - ref)
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.roll(np.roll(est, dy, 0), dx, 1)
            best = np.minimum(best, np.abs(sh - ref))
    return best


def bands(a):
    b0 = gaussian_filter(a, 0.8)
    b1 = gaussian_filter(a, 2.5)
    b2 = gaussian_filter(a, 6.0)
    return a - b0, b0 - b1, b1 - b2, b2      # hf, mid, low, dc


def main(scene, ckpt, cfg):
    dev = 'cuda'
    model = load_model(ckpt, cfg, dev).eval()
    model.arm_flow_selfsup()
    fs = sorted(glob.glob(os.path.join(D, 'visible_Enhance', scene, '*.png')))
    n = len(fs)

    print('%-6s %7s %7s %7s %7s %8s' %
          ('a0', 'own', 'shift2', 'shift4', 'own_ir', 'maxdrop%'))
    accA, accB = [], []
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
            wii = npi(flow_warp(i0, -(tt * f01i)))
        vmid, imid = arr(p(scene, 'vis', tm)), arr(p(scene, 'ir', tm))
        yv, yi = yy(vmid), yy(imid)
        sv, si = yv.std() + EPS, yi.std() + EPS
        ev = np.abs(yy(wvv) - yv) / sv
        ei = np.abs(yy(wii) - yi) / si
        m = ev > 1.5 * ei
        if m.mean() < 0.05:
            continue

        # A: does any small translation explain it?
        e0 = ev.copy()
        e2 = best_shift(yy(wvv), yv, 2) / sv
        e4 = best_shift(yy(wvv), yv, 4) / sv
        drop = 100 * (e0[m].mean() - e4[m].mean()) / (e0[m].mean() + EPS)
        print('%-6d %7.3f %7.3f %7.3f %7.3f %+8.1f' %
              (a0, e0[m].mean(), e2[m].mean(), e4[m].mean(), ei[m].mean(), drop))
        accA.append((e0[m].mean(), e2[m].mean(), e4[m].mean(), ei[m].mean()))

        # B: which band carries the residual?
        bw, bv = bands(yy(wvv)), bands(yv)
        bw_i, bv_i = bands(yy(wii)), bands(yi)
        be = np.zeros(4)
        bi = np.zeros(4)
        for k in range(4):
            be[k] = np.abs(bw[k] - bv[k])[m].mean() / sv
            bi[k] = np.abs(bw_i[k] - bv_i[k])[m].mean() / si
        accB.append((be, bi))

    if accA:
        a = np.array(accA)
        print('\nA. local shift search inside the fail region')
        print('   own flow      %.4f' % a[:, 0].mean())
        print('   +/2 px       %.4f  (%.1f%% recovered)' %
              (a[:, 1].mean(), 100 * (1 - a[:, 1].mean() / a[:, 0].mean())))
        print('   +/4 px       %.4f  (%.1f%% recovered)' %
              (a[:, 2].mean(), 100 * (1 - a[:, 2].mean() / a[:, 0].mean())))
        print('   infrared own  %.4f  <- the floor geometry could reach' %
              a[:, 3].mean())
    if accB:
        be = np.mean([b[0] for b in accB], axis=0)
        bi = np.mean([b[1] for b in accB], axis=0)
        print('\nB. band decomposition of the residual (hf -> dc)')
        print('   visible   hf %.4f   mid %.4f   low %.4f   dc %.4f' %
              tuple(be))
        print('   infrared  hf %.4f   mid %.4f   low %.4f   dc %.4f' %
              tuple(bi))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '0117_1620',
         'save/run_base2/epoch_3.pth',
         'configs/train/train-m3svd-base2.yaml')
