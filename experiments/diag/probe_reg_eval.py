"""Evaluate the regression-output run against the old pipeline, by number and by eye.

Scored against the fusion target T (not against the visible GT g, which rewards
*not* fusing). Reference points from earlier probes:

    blend (no interpolation)      20.266 dB / 0.2070
    fres_v1 full (base+res)       21.967 dB / 0.2099
    fres_v1 residual removed      22.646 dB / 0.1734   <- previous best
    oracle pick from true middle   --       / 0.1813
    dual-model upper bound        23.630 dB / 0.1470   (uses the real middle IR)
"""
import os
os.environ['OVERFIT_REGRESS_OUT'] = os.environ.get('OVERFIT_REGRESS_OUT', '1')
import sys
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from pathlib import Path
from torchvision import transforms

sys.path.insert(0, '.')
import models
import lpips as lpips_lib
import kornia

dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/vis_reg')
OUT.mkdir(parents=True, exist_ok=True)
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load(ck, cf):
    cfg = yaml.safe_load(open(cf))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ck, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def load_pair(video, L):
    vf = sorted((VR / video).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
    return a, b, ia, ib, g, ig


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


LP = lpips_lib.LPIPS(net='alex').to(dev).eval()
new_ck = sys.argv[1]
new_cfg = sys.argv[2]
m_new = load(new_ck, new_cfg)
m_old = load('save/run_fres_v1/epoch_3.pth', 'configs/train/train-m3svd-fres.yaml')

res = {}
print('=== regression output vs old pipeline (gap 8, scored against T) ===')
print('%-11s %-26s %-26s %-14s' % ('clip', 'new (reg+lap)', 'old fres_v1', 'blend'))
for video, L in SEGS:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        o_new = m_new(a, ia, b, ib, scale=(1.0, 1.0),
                      tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        o_old = m_old(a, ia, b, ib, scale=(1.0, 1.0),
                      tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        T = ftgt(g, ig)
        Bd = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
        cand = {'new': o_new, 'old': o_old, 'blend': Bd}
        for k, v in cand.items():
            res.setdefault(k, []).append(
                (psnr(v, T), float(LP(v * 2 - 1, T * 2 - 1).item())))
    print('%-11s ' % video + '  '.join(
        '%.2f/%.4f' % res[k][-1] for k in ('new', 'old', 'blend')), flush=True)

print()
print('%-8s %9s %9s' % ('cand', '->T dB', 'LPIPS'))
for k, v in res.items():
    print('%-8s %9.3f %9.4f' % (k, np.mean([x[0] for x in v]), np.mean([x[1] for x in v])))

# ---------------------------------------------------------------- visuals
print()
for video, L in SEGS[:2]:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        o_new = m_new(a, ia, b, ib, scale=(1.0, 1.0),
                      tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        o_old = m_old(a, ia, b, ib, scale=(1.0, 1.0),
                      tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        T = ftgt(g, ig)
        cells = [('GT', g), ('T', T), ('old', o_old), ('new', o_new),
                 ('blend', ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib))]
    ims = [(x[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
           for _, x in cells]
    h, w = ims[0].shape[:2]
    ncol = 3
    nrow = (len(ims) + ncol - 1) // ncol
    canvas = np.zeros((nrow * (h + 20), ncol * w, 3), np.uint8)
    for i, im in enumerate(ims):
        r, c = i // ncol, i % ncol
        canvas[r * (h + 20):r * (h + 20) + h, c * w:(c + 1) * w] = im
    Image.fromarray(canvas).save(OUT / ('%s_gap%d.png' % (video, G)))

    with torch.inference_mode():
        d = (a - b).abs().mean(1)[0]
        d = F.avg_pool2d(d[None, None], 31, 1, 15)[0, 0]
        cy, cx = np.unravel_index(int(d.argmax()), d.shape)
    bs, S = 120, 4
    y0 = max(0, min(h - bs, int(cy) - bs // 2))
    x0 = max(0, min(w - bs, int(cx) - bs // 2))
    zc = [np.array(Image.fromarray(im[y0:y0 + bs, x0:x0 + bs]).resize(
        (bs * S, bs * S), Image.NEAREST)) for im in ims]
    zh = zc[0].shape[0]
    zc_ = np.zeros((zh, len(zc) * zh, 3), np.uint8)
    for i, z in enumerate(zc):
        zc_[:, i * zh:(i + 1) * zh] = z
    Image.fromarray(zc_).save(OUT / ('%s_gap%d_zoom.png' % (video, G)))
    print('%-11s %s' % (video, ' | '.join(n for n, _ in cells)))
print('done ->', OUT)
