"""How tight should the per-modality cycle tolerance be?

The validity gate is the only thing standing between "route the geometry to the
infrared" and "average two fields measured by different estimators".  Its
tolerance is in full-resolution pixels, so it is an absolute quantity: a pair
whose round trip is off by more than ~1 px is not usable geometry.

Sweeping it shows whether the routing behaves as intended:
  bus    IR flow is out of distribution -> its cycle error is huge -> IR must drop
  night  IR flow is easy (bright people on black) -> its cycle error is small
         -> IR must take over
"""
import os, sys
import numpy as np, torch, torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
CROP = 320
SCENES = [('1230_1154', 365, 'bus'), ('0115_1829', 0, 'night'), ('0111_1753', 0, 'dusk'),
          ('0117_1620', 296, 'smoke'), ('0111_1716', 56, 'clean')]
TOLS = [0.4, 0.75, 1.5, 3.0]


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    fs = sorted(os.listdir(os.path.join(D, sub, s)))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(os.path.join(D, sub, s, '%06d.png' % i)).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - CROP // 2:h // 2 + CROP // 2,
             w // 2 - CROP // 2:w // 2 + CROP // 2].to(dev)


def psnr(a, b):
    return 10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


m = load_model('save/run_base2/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', dev).eval()
rec = {}
_o = m.tri.correct_flow


def spy(*a, **k):
    o = _o(*a, **k); rec['u01'], rec['u10'], rec['u01c'], rec['u10c'] = a[4], a[5], o[0], o[1]
    return o


m.tri.correct_flow = spy
print('%-8s %6s %8s %8s %8s %8s' % ('scene', 'tol', 'IRshare', '|d|', 'PSNR0', 'gain'))
for tol in TOLS:
    m.tri.bfec.tol_px = tol
    for sc, a0, tag in SCENES:
        v0, i0, v1, i1 = ld(sc, 'vis', a0), ld(sc, 'ir', a0), ld(sc, 'vis', a0 + 8), ld(sc, 'ir', a0 + 8)
        gt = torch.max(luma(ld(sc, 'vis', a0 + 4)), luma(ld(sc, 'ir', a0 + 4)))
        tt = torch.tensor([0.5], device=dev)
        with torch.inference_mode():
            m.tri.bfec.gate.fill_(0.0)
            m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)
            u01, u10 = rec['u01'], rec['u10']
            w0 = 0.5 * (flow_warp(v0, -0.5 * u01) + flow_warp(v1, -0.5 * u10))
            p0 = psnr(luma(w0), gt)
            m.tri.bfec.gate.fill_(1.0)
            m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)
            d = m.tri.bfec._last['d']; st = m.tri.bfec.stats
            w1 = 0.5 * (flow_warp(v0, -0.5 * rec['u01c']) + flow_warp(v1, -0.5 * rec['u10c']))
            p1 = psnr(luma(w1), gt)
            m.tri.bfec.gate.fill_(0.0)
        print('%-8s %6.2f %7.0f%% %8.2f %8.3f %+8.3f'
              % (tag, tol, 100 * st['w_ir_frac'], float(d.norm(dim=1).mean()), p0, p1 - p0))
