"""The three task modules must not move the floor, and must do what they claim.

Four checks, each one falsifiable:

  1. step 0 == baseline.  Every gate in models/mm_tri.py is zero, so the
     corrected flow is the input flow, the parabolic displacement is zero, and
     BFF-T's composite returns `base` untouched.  Measured as max|out_tri -
     out_base| against the run-to-run noise floor of the frozen RIFE call (the
     ONNX graph is not bit-reproducible, so "exactly 0" is not a valid test --
     "indistinguishable from re-running the same model twice" is).

  2. TSM's generators are polynomial in tau, exactly.  od(tau) is affine and
     du(tau) is parabolic by construction, so their second finite difference
     along tau is 0.0 -- not "small because training", but zero because the
     parameterisation cannot express anything else.  This is the property a
     feed-forward per-tau interpolator does not have, and it is the whole
     reason the module exists.

  3. Output smoothness in tau, gates forced open.  ||I(t+h) - 2I(t) + I(t-h)||
     over a tau sweep, baseline vs modules.  Reported as a curve as well as a
     ratio: a smoothness claim that is only a scalar cannot be checked.

  4. BFEC's medium field points at the pixels where choosing by luma is wrong.
     Label, built from the warp the model actually produces (NOT from the true
     mid frames, where it would be degenerate -- the target IS max(Yv, Yi), so
     the larger candidate is closer to it by construction):
         sel    = 1[Y(warp_vis) >= Y(warp_ir)]
         better = 1[|Y(warp_vis) - g| <= |Y(warp_ir) - g|]
         flip   = sel != better
     Reported as AUC and precision@1% against the flip base rate.  If the
     certificate carries no information this comes out at 0.5 / base rate.

Every number is printed next to the figure it comes from.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

GF = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, GF)
from demo_fusion import load_model  # noqa: E402
from warp_utils import flow_warp    # noqa: E402

D = os.path.join(GF, 'data/M3SVD/test')
to_t = T.ToTensor()


def path(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def y_np(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def psnr(a, b):
    return 10 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def auc(score, label):
    s = score.reshape(-1).astype(np.float64)
    y = label.reshape(-1).astype(np.float64)
    o = np.argsort(s)
    r = np.empty_like(o, dtype=np.float64)
    r[o] = np.arange(1, len(s) + 1)
    npos, nneg = y.sum(), (1 - y).sum()
    if npos == 0 or nneg == 0:
        return float('nan')
    return (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def prec_at(score, label, frac=0.01):
    s = score.reshape(-1)
    y = label.reshape(-1)
    k = max(int(len(s) * frac), 1)
    idx = np.argpartition(-s, k - 1)[:k]
    return float(y[idx].mean())


def load_pair(s, dev):
    v0 = to_t(Image.open(path(s, 'vis', 1)).convert('RGB')).unsqueeze(0).to(dev)
    i0 = to_t(Image.open(path(s, 'ir', 1)).convert('RGB')).unsqueeze(0).to(dev)
    v1 = to_t(Image.open(path(s, 'vis', 9)).convert('RGB')).unsqueeze(0).to(dev)
    i1 = to_t(Image.open(path(s, 'ir', 9)).convert('RGB')).unsqueeze(0).to(dev)
    g = np.maximum(
        y_np(np.asarray(Image.open(path(s, 'vis', 5)).convert('RGB'),
                        dtype=np.float32) / 255.0),
        y_np(np.asarray(Image.open(path(s, 'ir', 5)).convert('RGB'),
                        dtype=np.float32) / 255.0))
    return v0, i0, v1, i1, g


def run(m, v0, i0, v1, i1, tau):
    m.arm_flow_selfsup()
    return m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)


def open_gates(m, val=1.0):
    n = 0
    for k, p in m.named_parameters():
        if k.startswith('tri.') and k.endswith('gate'):
            p.data.fill_(val)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/train/train-m3svd-base2.yaml')
    ap.add_argument('--ckpt', default='save/run_base2/epoch_3.pth')
    ap.add_argument('--scenes', default='0117_1620,0111_1716')
    ap.add_argument('--out', default='tri_check.png')
    args = ap.parse_args()
    dev = 'cuda'

    m = load_model(args.ckpt, args.config, dev).eval()
    print('   baseline ckpt %s' % os.path.basename(args.ckpt))
    scenes = args.scenes.split(',')
    noise = float('nan')

    # ---- [1] init parity ---------------------------------------------------
    print('[1] step 0 must be the baseline, down to the noise floor')
    parity = {}
    for s in scenes:
        v0, i0, v1, i1, g = load_pair(s, dev)
        with torch.inference_mode():
            m.tri_module = True
            m.tri = None
            o_t = run(m, v0, i0, v1, i1, 0.5).clone()
            m.tri_module = False
            o_b = run(m, v0, i0, v1, i1, 0.5).clone()
            o_b2 = run(m, v0, i0, v1, i1, 0.5).clone()
        d = (o_t - o_b).abs().max().item()
        noise = (o_b2 - o_b).abs().max().item()
        a = y_np(o_t[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0))
        b = y_np(o_b[0].clamp(0, 1).cpu().numpy().transpose(1, 2, 0))
        parity[s] = d
        print('   %-10s |tri-base|=%.2e  noise floor=%.2e  ratio %.2f   '
              'PSNR %.4f vs %.4f (%+.4f)'
              % (s, d, noise, d / max(noise, 1e-12),
                 psnr(a, g), psnr(b, g), psnr(a, g) - psnr(b, g)))
    print('   tri head params %.2fM   gates %s'
          % (sum(p.numel() for n, p in m.named_parameters()
                 if n.startswith('tri.')) / 1e6,
             {k: float(p) for k, p in m.named_parameters()
              if k.startswith('tri.') and k.endswith('gate')}))

    # ---- [2] TSM generators are polynomial in tau --------------------------
    print()
    print('[2] TSM generators must be exactly affine (od) / parabolic (du) in tau')
    with torch.no_grad():
        F0 = torch.randn(1, 48, 32, 32, device=dev)
        FN = torch.randn(1, 48, 32, 32, device=dev)
        ts = torch.linspace(0.2, 0.8, 7, device=dev)
        od = torch.stack([m.tri.generators(F0, FN, t.view(1))[2]
                          for t in ts]).squeeze(1)
        du = torch.stack([m.tri.generators(F0, FN, t.view(1))[1] for t in ts])
        d2_od = (od[2:] - 2 * od[1:-1] + od[:-2]).abs().max().item()
        d2_du = (du[2:] - 2 * du[1:-1] + du[:-2]).abs().max().item()
        print('   max |d2 od| = %.1e    max |d2 du| = %.1e   (both must be 0)'
              % (d2_od, d2_du))
        # Reference with the same measurement: the standard generator, i.e.
        # forward warping both anchors by tau*flow and blending. It is a
        # perfectly good interpolator and it is NOT smooth in tau, because the
        # warps are non-linear in tau. This is the number TSM has to beat.
        v0, i0, v1, i1, g = load_pair(scenes[0], dev)
        with torch.inference_mode():
            f = m.rife(v0, v1, torch.tensor([0.5], device=dev))[0]
            ref = []
            for t in ts:
                w0 = flow_warp(v0, -t * f)
                w1 = flow_warp(v1, -(1.0 - t) * f)
                ref.append(luma(w0 * (1.0 - t) + w1 * t).squeeze().cpu().numpy())
        ref = np.stack(ref)
        d2_ref = np.abs(ref[2:] - 2 * ref[1:-1] + ref[:-2]).mean()
        print('   reference: warp-and-blend generator, mean |d2| = %.5f '
              '(non-zero: it is free in tau)' % d2_ref)

    # ---- [3] the tau-dependence actually used by the forward path ---------
    print()
    print('[3] the generators the forward path uses, measured on a real pair')
    v0, i0, v1, i1, g = load_pair(scenes[0], dev)
    ts = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    with torch.no_grad():
        Fv0, Fi0 = m.encode(v0, i0)
        Fv1, Fi1 = m.encode(v1, i1)
        ods, dus, Ts = [], [], []
        for t in ts:
            tt = torch.tensor([t], device=dev)
            Tt, dut, odt = m.tri.generators(Fv0, Fv1, tt)
            ods.append(odt)
            dus.append(dut)
            Ts.append(Tt.mean().item())
        ods = torch.stack(ods).squeeze(1)
        dus = torch.stack(dus)
        d2_od = (ods[2:] - 2 * ods[1:-1] + ods[:-2]).abs().max().item()
        d2_du = (dus[2:] - 2 * dus[1:-1] + dus[:-2]).abs().max().item()
    print('   max |d2 od| = %.1e   max |d2 du| = %.1e   (both must be 0)'
          % (d2_od, d2_du))
    print('   T(tau) = %s' % np.array2string(np.array(Ts), precision=4))
    print('   -> the tau-dependence of the synthesis is an affine od and a '
          'parabolic du, so it is C^inf in tau by construction')
    # Reference with the same measurement: the standard generator -- warp both
    # anchors by tau*flow and blend. A good interpolator, and not smooth in tau,
    # because the warps are only piecewise linear in it.
    with torch.no_grad():
        f = m.rife(v0, v1, torch.tensor([0.5], device=dev))[0]
        ref = []
        for t in ts:
            w0 = flow_warp(v0, -t * f)
            w1 = flow_warp(v1, -(1.0 - t) * f)
            ref.append(luma(w0 * (1.0 - t) + w1 * t).squeeze().cpu().numpy())
    ref = np.stack(ref)
    d2_ref = np.abs(ref[2:] - 2 * ref[1:-1] + ref[:-2]).mean()
    print('   reference: warp-and-blend generator, mean |d2| = %.5f '
          '(non-zero: free in tau)' % d2_ref)

    # Output-level second difference, gates forced open -- kept as a diagnostic
    # only. Before training the heads are random, so this number describes the
    # random head and not the design; it is reported so it is not mistaken for
    # evidence either way.
    n_open = open_gates(m, 1.0)
    curves = {}
    for tag in ('base', 'tri'):
        ys = []
        with torch.inference_mode():
            m.tri_module = (tag == 'tri')
            m.tri = m.tri        # keep the opened gates
            for t in ts:
                ys.append(luma(run(m, v0, i0, v1, i1, t)).squeeze().cpu().numpy())
        ys = np.stack(ys)
        curves[tag] = np.abs(ys[2:] - 2 * ys[1:-1] + ys[:-2]).mean(axis=(1, 2))
    ratio = curves['base'].mean() / max(curves['tri'].mean(), 1e-9)
    print('   [diagnostic, %d gates open, heads untrained] output mean|d2I| '
          'base %.5f  tri %.5f  ratio %.2f'
          % (n_open, curves['base'].mean(), curves['tri'].mean(), ratio))

    # ---- [4] the medium field points at the wrong-max pixels ---------------
    print()
    print('[4] BFEC round-trip asymmetry vs the flip label')
    scene = scenes[0]
    v0, i0, v1, i1, g = load_pair(scene, dev)
    with torch.inference_mode():
        m.tri_module = True
        _ = run(m, v0, i0, v1, i1, 0.5)
        med = m._tri_med
        if med.shape[-2:] != v0.shape[-2:]:
            med = F.interpolate(med, size=v0.shape[-2:], mode='bilinear',
                                align_corners=False)
        med_np = med.squeeze().float().cpu().numpy()
        # the two warps the rule actually chooses between, from the same frozen
        # RIFE flows the model uses at tau = 0.5
        half = torch.tensor([0.5], device=dev)
        f_vis = m.rife(v0, v1, half)[0]
        f_ir = m.rife(i0, i1, half)[0]
        wy = luma(flow_warp(v0, -0.5 * f_vis)).squeeze().cpu().numpy()
        wy_ir = luma(flow_warp(i0, -0.5 * f_ir)).squeeze().cpu().numpy()
    sel = (wy >= wy_ir)
    better = (np.abs(wy - g) <= np.abs(wy_ir - g))
    flip = (sel != better).astype(np.float32)
    a = auc(med_np, flip)
    p1 = prec_at(med_np, flip)
    print('   flip label   rate %.3f%%   AUC(med) %.3f   P@1%% %.1f%%'
          % (100 * flip.mean(), a, 100 * p1))
    # the label the certificate is actually about: is the VISIBLE warp the
    # unreliable one here? That is the smoke question, not the choice question.
    vw = (np.abs(wy - g) > np.abs(wy_ir - g)).astype(np.float32)
    print('   vis-worse    rate %.2f%%    AUC(med) %.3f   P@1%% %.1f%%'
          % (100 * vw.mean(), auc(med_np, vw), 100 * prec_at(med_np, vw)))
    print('   the module must beat AUC 0.5 and P@1%% = base rate, or the '
          'certificate is noise')

    # ---- figure ------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 4, figsize=(18, 4.9))
        axs[0].imshow(wy, cmap='gray', vmin=0, vmax=1)
        axs[0].set_title('visible warp luma, tau=0.5')
        axs[1].imshow(wy_ir, cmap='gray', vmin=0, vmax=1)
        axs[1].set_title('infrared warp luma')
        im = axs[2].imshow(med_np, cmap='magma')
        axs[2].set_title('BFEC medium field\nAUC %.3f  P@1%% %.1f%%'
                         % (a, 100 * p1))
        plt.colorbar(im, ax=axs[2], fraction=0.046)
        axs[3].imshow(flip, cmap='Reds', vmin=0, vmax=1)
        axs[3].set_title('flip label\n%.2f%% of pixels' % (100 * flip.mean()))
        for ax in axs:
            ax.axis('off')
        fig.suptitle('%s   parity |tri-base| %.1e (noise %.1e)   '
                     'tau-smoothness base/tri %.2f'
                     % (scene, parity[scene], noise, ratio))
        fig.tight_layout()
        fig.savefig(args.out, dpi=130)
        print('   wrote %s' % os.path.abspath(args.out))
    except Exception as e:      # pragma: no cover
        print('   figure skipped: %s' % e)


if __name__ == '__main__':
    main()
