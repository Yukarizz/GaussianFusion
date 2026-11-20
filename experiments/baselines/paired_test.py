"""Per-clip paired comparison, because the differences are at the noise floor.

The aggregate table cannot tell +0.03 dB from zero: the naive baseline alone
moves 0.03 dB between runs.  Same clips, same anchors, same tau -- only the
checkpoint changes -- turns it into a paired test with 30 samples, so the
difference gets a standard error and a win count.
"""
import glob, os, sys
import numpy as np, torch, torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
CFG = 'configs/train/train-m3svd-tri-v2.yaml'
MODELS = [('v2', 'save/run_tri_v2/epoch_3.pth', CFG),
          ('du3', 'save/run_tri_du3/epoch_3.pth', 'configs/train/train-m3svd-tri-du3.yaml'),
          ('ctl3', 'save/run_tri_ctl3/epoch_3.pth', 'configs/train/train-m3svd-tri-ctl3.yaml'),
          ('combo', 'save/run_tri_combo/epoch_3.pth', 'configs/train/train-m3svd-tri-combo.yaml')]
if os.environ.get('MODELS'):
    MODELS = []
    for spec in os.environ['MODELS'].split(';'):
        n, c, g = spec.split('|')
        MODELS.append((n, c, g))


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


ms = [(n, load_model(c, g, dev).eval()) for n, c, g in MODELS]
scenes = sorted(os.listdir(os.path.join(D, 'visible_Enhance')))
tab = {n: [] for n, _ in ms}
for s in scenes:
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0 = n // 2 - 4
    v0, i0 = ld(s, 'vis', a0), ld(s, 'ir', a0)
    v1, i1 = ld(s, 'vis', a0 + 8), ld(s, 'ir', a0 + 8)
    gt = torch.max(luma(ld(s, 'vis', a0 + 4)), luma(ld(s, 'ir', a0 + 4)))
    tt = torch.tensor([0.5], device=dev)
    for name, m in ms:
        with torch.inference_mode():
            o = luma(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
        tab[name].append(psnr(o, gt))

ref = np.array(tab['v2'])
print('%-6s %8s %8s %8s %8s' % ('model', 'mean', 'vs v2', 'stderr', 'wins'))
for name, _ in ms:
    a = np.array(tab[name])
    d = a - ref
    se = d.std(ddof=1) / np.sqrt(len(d))
    print('%-6s %8.4f %+8.4f %8.4f %5d/%-2d  t=%+.2f'
          % (name, a.mean(), d.mean(), se, int((d > 0).sum()), len(d),
             d.mean() / (se + 1e-12)))
