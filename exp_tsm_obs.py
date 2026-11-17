"""Is TSM's parabolic displacement unobservable, or just small?

TSM adds du as a COMMON displacement to all four warps: every endpoint moves
together, so the rendered frame is translated as a whole.  A photometric loss is
nearly invariant to that -- there is no relative misalignment to punish -- which
would explain why |du| stayed at 0.01 px through training.

Test: inject a known displacement into the corrected flows, in the common form
(u01+d, u10+d) and in the differential form (u01+d, u10-d), and measure how much
the output actually moves.  Same magnitude, so the ratio is the observability
gap.
"""
import glob, os, sys
import numpy as np, torch, torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
CFG = 'configs/train/train-m3svd-tri-v2.yaml'
SC = ['0115_1829', '0111_1753', '0117_1620', '0111_1716', '1230_1154']


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - 160:h // 2 + 160, w // 2 - 160:w // 2 + 160].to(dev)


def psnr(a, b):
    return 10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


m = load_model('save/run_tri_v2/epoch_3.pth', CFG, dev).eval()
_orig = m.tri.correct_flow
MODE = {'mode': 'none', 'd': 0.0}


def patched(*a, **k):
    u, v, med = _orig(*a, **k)
    d = MODE['d']
    if d == 0:
        return u, v, med
    dd = torch.zeros_like(u)
    dd[:, 0] = d
    if MODE['mode'] == 'common':
        return u + dd, v + dd, med
    return u + dd, v - dd, med


m.tri.correct_flow = patched

print('%-10s %8s %10s %10s' % ('scene', 'd(px)', 'common dB', 'diff dB'))
agg = {'common': [], 'diff': []}
for s in SC:
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0 = n // 2 - 4
    v0, i0, v1, i1 = ld(s, 'vis', a0), ld(s, 'ir', a0), ld(s, 'vis', a0 + 8), ld(s, 'ir', a0 + 8)
    gt = torch.max(luma(ld(s, 'vis', a0 + 4)), luma(ld(s, 'ir', a0 + 4)))
    tt = torch.tensor([0.5], device=dev)
    base = None
    row = {}
    for mode in ('common', 'diff'):
        for d in (0.5, 1.0, 2.0):
            MODE.update(mode=mode, d=d)
            with torch.inference_mode():
                out = luma(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
            if base is None:
                MODE.update(mode='none', d=0.0)
                with torch.inference_mode():
                    base = luma(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
            row[(mode, d)] = psnr(out, gt) - psnr(base, gt)
    for mode in ('common', 'diff'):
        for d in (0.5, 1.0, 2.0):
            agg[mode].append(row[(mode, d)])
    print('%-10s %8.1f %10.3f %10.3f' % (s, 1.0, row[('common', 1.0)], row[('diff', 1.0)]))

print('\nmean over clips, delta PSNR vs undisturbed, as a function of |d|')
for mode in ('common', 'diff'):
    a = np.array(agg[mode]).reshape(len(SC), 3).mean(axis=0)
    print('  %-7s  d=0.5 %+0.4f   d=1.0 %+0.4f   d=2.0 %+0.4f' % (mode, a[0], a[1], a[2]))
