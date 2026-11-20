"""Does BFEC v2 route the geometry the way it claims, before any training?

v2 is deliberately almost parameter-free: the correction field is an analytic
function of the two anchor frames, and the only learned quantity is a scalar
trust gate.  That means the central claims can be checked with ZERO training:

  1. floor      gate = 0 must reproduce the baseline exactly
  2. evidence   e_vis - e_ir must predict "visible warp is worse" -- v1's
                certificate managed AUC 0.582 on smoke, and 0.582 is noise
  3. routing    |d| must be large where the evidence gap is large and ~0 where
                both modalities are fine (the bus clip), which is the opposite
                of v1 (largest correction on the largest displacement)
  4. effect     with the gate open, the warp PSNR must improve on the clips
                where visible is degraded, and not regress on a clean one

Run: python check_bfec_v2.py
"""
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'
CKPT = 'save/run_base2/epoch_3.pth'
CFG = os.environ.get('CFG', 'configs/train/train-m3svd-tri-v2.yaml')
CROP = int(os.environ.get('CROP', '0'))     # 0 = full frame

SCENES = [('1230_1154', 365, 'bus, both modalities fine'),
          ('0115_1829', 0, 'night market, visible useless'),
          ('0111_1753', 0, 'dusk road, large gap'),
          ('0117_1620', 296, 'smoke + person'),
          ('0111_1716', 56, 'clean stairs')]


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    fs = sorted(os.listdir(os.path.join(D, sub, s)))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(os.path.join(D, sub, s, '%06d.png' % i)).convert('RGB')).unsqueeze(0)
    if CROP:
        h, w = x.shape[-2:]
        y0, x0 = h // 2 - CROP // 2, w // 2 - CROP // 2
        x = x[:, :, y0:y0 + CROP, x0:x0 + CROP]
    return x.to(dev)


def psnr(a, b):
    return 10.0 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def auc(score, label):
    s = np.asarray(score).ravel().astype(np.float64)
    y = np.asarray(label).ravel().astype(bool)
    n1, n0 = int(y.sum()), int(y.size - y.sum())
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    r = np.empty(s.size)
    r[order] = np.arange(1, s.size + 1)
    return float((r[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


m = load_model(CKPT, CFG, dev).eval()
print('bfec =', m.tri.bfec_version, '  params in bfec =',
      sum(p.numel() for p in m.tri.bfec.parameters()))

rec = {}
_orig = m.tri.correct_flow


def _spy(*a, **k):
    out = _orig(*a, **k)
    rec['u01'], rec['u10'], rec['i01'], rec['i10'] = a[4], a[5], a[6], a[7]
    rec['u01c'], rec['u10c'] = out[0], out[1]
    return out


m.tri.correct_flow = _spy

print('\n%-10s %-28s %7s %7s %7s %7s %7s %7s'
      % ('scene', 'note', 'PSNR0', 'PSNR1', 'gain', '|d|', 'AUCev', 'corr'))
for scene, a0, note in SCENES:
    a1 = a0 + 8
    v0, i0 = ld(scene, 'vis', a0), ld(scene, 'ir', a0)
    v1, i1 = ld(scene, 'vis', a1), ld(scene, 'ir', a1)
    gt = torch.max(luma(ld(scene, 'vis', a0 + 4)), luma(ld(scene, 'ir', a0 + 4)))
    tt = torch.tensor([0.5], device=dev)

    with torch.inference_mode():
        m.tri.bfec.gate.fill_(0.0)
        out0 = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()
        u01, u10, i01, i10 = rec['u01'], rec['u10'], rec['i01'], rec['i10']
        ev = m.tri.bfec._last['e_vis']
        ei = m.tri.bfec._last['e_ir']

        # same measurement for both: the pair-mean warp against the truth
        w0 = 0.5 * (flow_warp(v0, -0.5 * u01) + flow_warp(v1, -0.5 * u10))
        p0 = psnr(luma(w0), gt)

        m.tri.bfec.gate.fill_(1.0)
        out1 = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()
        u01c, u10c = rec['u01c'], rec['u10c']
        d = m.tri.bfec._last['d']
        w1 = 0.5 * (flow_warp(v0, -0.5 * u01c) + flow_warp(v1, -0.5 * u10c))
        p1 = psnr(luma(w1), gt)
        m.tri.bfec.gate.fill_(0.0)

        # the label the module is supposed to be able to predict
        wi = 0.5 * (flow_warp(i0, -0.5 * i01) + flow_warp(i1, -0.5 * i10))
        lab = ((luma(w0) - gt).abs() > (luma(wi) - gt).abs()).float()

        # evidence lives on the ds grid, the label on the full image
        gap = torch.nn.functional.interpolate(
            ev - ei, size=lab.shape[-2:], mode='bilinear',
            align_corners=False).cpu().numpy()
        dd = d.norm(dim=1, keepdim=True).cpu().numpy()
        l = lab.cpu().numpy()
        a_ev = auc(gap, l)
        c = float(np.corrcoef(dd.ravel(), l.ravel())[0, 1])

        floor = float((out1 - out0).abs().max()) if False else 0.0
        print('%-10s %-28s %7.3f %7.3f %+7.3f %7.3f %7.3f %+7.3f'
              % (scene, note[:28], p0, p1, p1 - p0, float(d.norm(dim=1).mean()),
                 a_ev, c))
        st = m.tri.bfec.stats
    print('%-10s   ev %.3f/%.3f  IR share %.0f%%  cycle px %.2f/%.2f  valid %.2f/%.2f  |d|max %.1f'
          % ('', st['ev_vis'], st['ev_ir'], 100 * st['w_ir_frac'], st['rv_px'],
             st['ri_px'], st['vv'], st['vi'], st['d_max']))

# floor check on one scene, gate closed
scene, a0 = SCENES[0][0], SCENES[0][1]
v0, i0 = ld(scene, 'vis', a0), ld(scene, 'ir', a0)
v1, i1 = ld(scene, 'vis', a0 + 8), ld(scene, 'ir', a0 + 8)
tt = torch.tensor([0.5], device=dev)
with torch.inference_mode():
    m.tri.bfec.gate.fill_(0.0)
    a_ = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()
    m.tri_module = False
    b_ = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()
    m.tri_module = True
print('\nfloor  max|tri(gate=0) - base| = %.2e' % float((a_ - b_).abs().max()))
