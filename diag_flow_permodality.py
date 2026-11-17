"""How good is the infrared flow, measured INSIDE the infrared modality?

The earlier claim "the infrared flow is worse than the visible flow everywhere"
was measured against the fused ground truth max(Y_vis, Y_ir).  That comparison
is confounded: an infrared frame cannot match a visible-looking target whatever
its flow does, because the appearance differs by more than any displacement.

The clean test is within-modality: warp IR frame 0 to tau, compare with the REAL
IR frame at tau.  Same for visible.  Only then are the two numbers comparable.
"""
import os, sys, glob
import numpy as np, torch, torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
CROP = 320
PAIRS = [('1230_1154', 365, 'bus'), ('0115_1829', 0, 'night'),
         ('0111_1753', 0, 'dusk'), ('0117_1620', 296, 'smoke'),
         ('0111_1716', 56, 'clean')]


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - CROP // 2:h // 2 + CROP // 2,
             w // 2 - CROP // 2:w // 2 + CROP // 2].to(dev)


def psnr(a, b):
    return 10 * np.log10(1 / max(float(((a - b) ** 2).mean()), 1e-12))


m = load_model('save/run_base2/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', dev).eval()
print('%-8s %10s %10s %10s %8s' % ('scene', 'vis flow', 'ir flow', '-> better', 'diff'))
for sc, a0, tag in PAIRS:
    out = {}
    for mod in ('vis', 'ir'):
        x0, x1 = ld(sc, mod, a0), ld(sc, mod, a0 + 8)
        gt = luma(ld(sc, mod, a0 + 4))
        with torch.inference_mode():
            f = m.rife(x0, x1, torch.tensor([0.5], device=dev))[0]
            mid = 0.5 * (flow_warp(x0, -0.5 * f) + flow_warp(x1, -0.5 * f))
        out[mod] = psnr(luma(mid), gt)
    win = 'vis' if out['vis'] > out['ir'] else 'ir'
    print('%-8s %10.2f %10.2f %10s %+8.2f'
          % (tag, out['vis'], out['ir'], win, out['ir'] - out['vis']))
