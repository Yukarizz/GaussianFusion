"""Is the Gaussian render actually connected to the output?

Evidence that it is not: sweeping shape_scale from 1.0 to 0.20 changes the
rendered kernels by 16x in area, yet the final frame is visually identical and
->T moves by less than 0.03 dB. forward() ends with

    output = base + res_head([render, base, w0, wn, i0, inn])

so if the head has learned to ignore its first input, the render branch is
dead weight and no amount of tuning loss/kernels can matter.

Three probes, each cheap and decisive:
  1. replace the renderer with a constant image and measure the output delta;
  2. sweep shape_scale and measure the output delta;
  3. report how much of the output variance comes from base vs res.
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
import kornia

dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
SEGS = [("1207_1712", 450), ("0114_1609", 815)]
G = 8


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


def load_pair(video, L):
    vf = sorted((VR / video).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
    return a, b, ia, ib, g, ig


orig = m._render_gaussian_params


def run(a, ia, b, ib):
    with torch.inference_mode():
        return m(a, ia, b, ib, scale=(1.0, 1.0),
                 tau=torch.tensor([0.5], device=dev)).clamp(0, 1)


print('%-11s %12s %12s %12s' % ('clip', 'd(shape=.2)', 'd(render=0)', 'res_abs'))
for video, L in SEGS:
    a, b, ia, ib, g, ig = load_pair(video, L)

    m.shape_scale = 1.0
    m._render_gaussian_params = orig
    o_ref = run(a, ia, b, ib)

    m.shape_scale = 0.2
    o_s = run(a, ia, b, ib)

    # renderer returns a constant mid-grey image of the right shape
    def const_render(color_all, cov_all, xyz_all, opacity_all, scale_h, scale_w,
                     H, W, *a2, **kw):
        n = color_all.shape[1]
        return torch.full((color_all.shape[0], 3, H, W), 0.5,
                          device=color_all.device, dtype=color_all.dtype)
    m.shape_scale = 1.0
    m._render_gaussian_params = const_render
    o_c = run(a, ia, b, ib)
    m._render_gaussian_params = orig

    d_s = float((o_s - o_ref).abs().mean())
    d_c = float((o_c - o_ref).abs().mean())
    arr = np.array([])
    print('%-11s %12.5f %12.5f %12.5f' % (video, d_s, d_c,
                                          float(m._temporal_stats.get('res_abs_mean', -1))))
    del arr

# how much of the output is base?
print()
print('=== is the output just base? (residual-free vs full) ===')
last = m.res_head[-1]
w0 = last.weight.detach().clone()
b0 = last.bias.detach().clone()
for video, L in SEGS:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        o_full = run(a, ia, b, ib)
        last.weight.data.zero_(); last.bias.data.zero_()
        o_zero = run(a, ia, b, ib)
        last.weight.data.copy_(w0); last.bias.data.copy_(b0)
        T = ftgt(g, ig)
        p = lambda x: float(-10 * torch.log10(((x - T) ** 2).mean() + 1e-12))
        # correlation between res and the negative of base's error
        res = o_full - o_zero
        print('%-11s full %.3f  nores %.3f  |res| %.4f  corr(res, T-base) %+.3f'
              % (video, p(o_full), p(o_zero), float(res.abs().mean()),
                 float(torch.corrcoef(torch.stack([
                     res.flatten(), (T - o_zero).flatten()]))[0, 1])))
