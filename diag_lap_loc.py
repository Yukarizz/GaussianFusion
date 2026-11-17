"""The global lap dropped. Where?

Sharpness inside the hint region can rise while the global number falls, since R
is only 10% of the pixels.  This splits lap(new)/lap(old) by region over a few
clips, so the cost is localised instead of averaged away.
"""
import glob, os
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import sys
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
CFG = 'configs/train/train-m3svd-tri-v2.yaml'
SC = ['0115_1829', '0115_1834', '0111_1753', '0118_1904', '0117_1620', '0111_1716',
      '1230_1154', '1208_1717']


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - 160:h // 2 + 160, w // 2 - 160:w // 2 + 160].to(dev)


def lap(x):
    return (x - F.avg_pool2d(x, 3, 1, 1)).abs()


mo = load_model('save/run_tri/epoch_3.pth', CFG, dev).eval()
mn = load_model('save/run_tri_v2/epoch_3.pth', CFG, dev).eval()
print('%-11s %9s %9s %9s %9s' % ('scene', 'lapIn', 'lapOut', 'errIn', 'errOut'))
agg = []
for s in SC:
    n = len(glob.glob(os.path.join(D, 'visible_Enhance', s, '*.png')))
    a0 = n // 2 - 4
    v0, i0, v1, i1 = ld(s, 'vis', a0), ld(s, 'ir', a0), ld(s, 'vis', a0 + 8), ld(s, 'ir', a0 + 8)
    gt = torch.max(luma(ld(s, 'vis', a0 + 4)), luma(ld(s, 'ir', a0 + 4)))
    tt = torch.tensor([0.5], device=dev)
    with torch.inference_mode():
        oo = luma(mo(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
        on = luma(mn(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
        foc = mn.tri.bfec._focus['vis']
        R = (foc >= torch.quantile(foc.flatten().float(), 0.90)).float()
        Ro = 1 - R
        li, lo = lap(oo), lap(on)
        ri = float((li * R).sum() / (R.sum() + 1e-6)) / (float((lo * R).sum() / (R.sum() + 1e-6)) + 1e-9)
        ro = float((li * Ro).sum() / (Ro.sum() + 1e-6)) / (float((lo * Ro).sum() / (Ro.sum() + 1e-6)) + 1e-9)
        ei = float(((oo - gt) ** 2 * R).sum() / (R.sum() + 1e-6)) / (float(((on - gt) ** 2 * R).sum() / (R.sum() + 1e-6)) + 1e-12)
        eo = float(((oo - gt) ** 2 * Ro).sum() / (Ro.sum() + 1e-6)) / (float(((on - gt) ** 2 * Ro).sum() / (Ro.sum() + 1e-6)) + 1e-12)
    agg.append((ri, ro, ei, eo))
    print('%-11s %9.3f %9.3f %9.3f %9.3f' % (s, ri, ro, ei, eo))
a = np.array(agg).mean(axis=0)
print('\nmean  lap_old/lap_new  inside R %.3f   outside R %.3f' % (a[0], a[1]))
print('      mse_old/mse_new  inside R %.3f   outside R %.3f' % (a[2], a[3]))
print('      (>1 means the new model is softer / less accurate)')
