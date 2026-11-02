"""Kill the residual head and see what the model degrades to.

forward() ends with

    res    = res_head([render, base, w0, wn, i0, inn])
    output = base + res

where ``base`` is the fused double exposure (sharp, but doubled). The residual
head is a plain conv stack -- hence band-limited -- so if it has learned to
"fix" the double exposure it can only do so by pulling pixels towards their
local mean, i.e. by turning the ghost into haze. Zeroing its last layer makes
``res == 0`` exactly, so the output becomes ``base``.

We measure ->T and LPIPS for full / half-residual / no-residual and dump grids
for the worst-case crowd clip.
"""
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

dev = 'cuda'
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/vis_res')
OUT.mkdir(parents=True, exist_ok=True)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(sys.argv[2]))
m = models.make(cfg['model']).to(dev)
sd = torch.load(sys.argv[1], map_location='cpu')
if isinstance(sd, dict) and 'model' in sd:
    sd = sd['model']
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()
LP = lpips_lib.LPIPS(net='alex').to(dev).eval()

SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
G = 8


def load_pair(video, L):
    vf = sorted((VR / video).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
    return a, b, ia, ib, g, ig


def run(a, b, ia, ib):
    with torch.inference_mode():
        return m(a, ia, b, ib, scale=(1.0, 1.0),
                 tau=torch.tensor([0.5], device=dev)).clamp(0, 1), \
               dict(m._temporal_stats)


last = m.res_head[-1]
w_orig = last.weight.detach().clone()
b_orig = last.bias.detach().clone()
print('res_head last layer |W| mean %.5f  max %.5f  |b| mean %.5f' %
      (float(w_orig.abs().mean()), float(w_orig.abs().max()),
       float(b_orig.abs().mean())))

print()
print('=== residual head ablation (5 large-motion clips, gap 8) ===')
print('%-10s %10s %10s %10s' % ('mode', '->T dB', 'LPIPS', 'res_frac'))
for mode in ('full', 'half', 'zero'):
    if mode == 'full':
        last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)
    elif mode == 'half':
        last.weight.data.copy_(0.5 * w_orig); last.bias.data.copy_(0.5 * b_orig)
    else:
        last.weight.data.zero_(); last.bias.data.zero_()
    ps, lps, rf = [], [], []
    for video, L in SEGS:
        a, b, ia, ib, g, ig = load_pair(video, L)
        o, st = run(a, b, ia, ib)
        T = ftgt(g, ig)
        with torch.inference_mode():
            ps.append(float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12)))
            lps.append(float(LP(o * 2 - 1, T * 2 - 1).item()))
        rf.append(st.get('res_frac', 0.0))
    print('%-10s %10.3f %10.4f %10.3f' % (mode, np.mean(ps), np.mean(lps), np.mean(rf)))

last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)

# ---------------------------------------------------------------- visuals
print()
print('=== dumping visuals ===')
for clip, L in SEGS[:2]:
    a, b, ia, ib, g, ig = load_pair(clip, L)
    with torch.inference_mode():
        T = ftgt(g, ig)
        Bd = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
    cells = [('GT', g), ('T', T), ('blend', Bd)]
    for mode in ('full', 'half', 'zero'):
        if mode == 'full':
            last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)
        elif mode == 'half':
            last.weight.data.copy_(0.5 * w_orig); last.bias.data.copy_(0.5 * b_orig)
        else:
            last.weight.data.zero_(); last.bias.data.zero_()
        o, st = run(a, b, ia, ib)
        cells.append((mode, o))
        print('%-11s %-5s res_frac %.3f  ->T %.2f dB' % (
            clip, mode, st.get('res_frac', 0), float(
                -10 * torch.log10(((o - T) ** 2).mean() + 1e-12))))
    last.weight.data.copy_(w_orig); last.bias.data.copy_(b_orig)

    ims = [(t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
           for _, t in cells]
    h, w = ims[0].shape[:2]
    ncol = 3
    nrow = (len(ims) + ncol - 1) // ncol
    canvas = np.zeros((nrow * (h + 20), ncol * w, 3), np.uint8)
    for i, im in enumerate(ims):
        r, c = i // ncol, i % ncol
        canvas[r * (h + 20):r * (h + 20) + h, c * w:(c + 1) * w] = im
    Image.fromarray(canvas).save(OUT / ('%s_gap%d_ablate.png' % (clip, G)))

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
    Image.fromarray(zc_).save(OUT / ('%s_gap%d_zoom.png' % (clip, G)))
    print('%-11s labels: %s  crop (%d,%d)' % (clip, ' | '.join(n for n, _ in cells), x0, y0))
print('done ->', OUT)
