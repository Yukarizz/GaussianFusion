"""Scan kernel-size / weight-sharpness knobs at inference time, no retraining.

Two runtime attributes of the GaussianFusion model control how much the render
acts like a blurring average instead of a reconstruction:

  * shape_scale : multiplies every Cholesky term (so it also scales the
                  ``0.5 * scale`` floor that otherwise locks sigma to half a
                  grid cell).
  * alpha_pow   : rasterization weight becomes opacity ** alpha_pow, turning
                  the weighted mean into a soft-argmax over contributors.

We measure both against the fusion target T and dump visual grids for the
worst-case clip (crowd, |f01| = 41 px) and a benign clip (tree, 3.4 px).
"""
import sys
import itertools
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
OUT = Path('save/vis_shape')
OUT.mkdir(parents=True, exist_ok=True)


def load_model(ckpt, cfgp):
    cfg = yaml.safe_load(open(cfgp))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m, cfg


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
G = 8

SHAPES = [1.0, 0.8, 0.6, 0.45, 0.3, 0.2]
COMPOSITE = [False, True]

m, cfg = load_model(sys.argv[1], sys.argv[2])
LP = lpips_lib.LPIPS(net='alex').to(dev).eval()

cap = {}
orig_render = m._render_gaussian_params


def wrapped(color_all, cov_all, xyz_all, opacity_all, *a, **kw):
    cap['cov'] = cov_all.detach()
    cap['scales'] = a[:2]
    return orig_render(color_all, cov_all, xyz_all, opacity_all, *a, **kw)


m._render_gaussian_params = wrapped


def load_pair(video, L):
    vf = sorted((VR / video).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
    return a, b, ia, ib, g, ig


# ---------------------------------------------------------------- kernel stats
print('=== kernel geometry (same-frame input a,a -> zero displacement) ===')
print('%-11s %7s %7s %7s %7s %8s %8s %8s' %
      ('clip/input', 'gscale', 'sh', 'sw', 'L11med', 'L11p95', 'L22med', 'clip%'))
for video, L in SEGS[:2]:
    a, b, ia, ib, g, ig = load_pair(video, L)
    for tag, (p, q, ip, iq) in {'a,a': (a, a, ia, ia), 'a,b': (a, b, ia, ib)}.items():
        with torch.inference_mode():
            m(p, ip, q, iq, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
        cov = cap['cov'][0]                      # [N, 3]
        sh, sw = cap['scales'][0], cap['scales'][1]
        minw = max(m.min_std_base, 0.5 * sw)
        minh = max(m.min_std_base * 1.18, 0.5 * sh)
        L11 = cov[:, 0] * sw / 2 + minw
        L22 = cov[:, 2] * sh / 2 + minh
        rad = 3.0 * L11.clamp_min(L22)           # ~3 sigma support
        q = lambda t, f: float(torch.quantile(t.float(), f))
        print('%-11s %7.3f %7.2f %7.2f %8.2f %8.2f %8.2f %8.1f%%' %
              ('%s/%s' % (video, tag), float(m.cov_scale), float(sh), float(sw),
               q(L11, .5), q(L11, .95), q(L22, .5),
               100.0 * float((rad > 5).float().mean())))

# ------------------------------------------------------------------- sweep
print()
print('=== sweep vs fusion target T (5 large-motion clips, gap 8) ===')
print('%-6s %6s %9s %9s %9s' % ('shape', 'comp', '->T dB', 'LPIPS', 'vs blend dB'))
rows = []
base = {}
for video, L in SEGS:
    a, b, ia, ib, g, ig = load_pair(video, L)
    with torch.inference_mode():
        bvis = 0.5 * a + 0.5 * b
        ibvis = 0.5 * ia + 0.5 * ib
        Bd = ftgt(bvis, ibvis)
        T = ftgt(g, ig)
    base[video] = float(-10 * torch.log10(((Bd - T) ** 2).mean() + 1e-12))

for sh, cp in itertools.product(SHAPES, COMPOSITE):
    m.shape_scale = sh
    m.alpha_composite = cp
    ps, lps = [], []
    for video, L in SEGS:
        a, b, ia, ib, g, ig = load_pair(video, L)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0),
                  tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
            T = ftgt(g, ig)
            ps.append(float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12)))
            lps.append(float(LP(o * 2 - 1, T * 2 - 1).item()))
    d = np.mean(ps) - np.mean(list(base.values()))
    rows.append((sh, cp, np.mean(ps), np.mean(lps), d))
    print('%-6.2f %6s %9.3f %9.4f %+9.2f' % (sh, cp, np.mean(ps), np.mean(lps), d))

print()
print('blend baseline ->T: %.3f dB' % np.mean(list(base.values())))

# -------------------------------------------------------------------- visuals
print()
print('=== dumping visuals ===')


def grid(clip, L):
    a, b, ia, ib, g, ig = load_pair(clip, L)
    cells = []
    with torch.inference_mode():
        T = ftgt(g, ig)
        Bd = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
    cells.append(('GT', g))
    cells.append(('T', T))
    cells.append(('blend', Bd))
    for sh, cp in itertools.product(SHAPES, COMPOSITE):
        m.shape_scale = sh
        m.alpha_composite = cp
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0),
                  tau=torch.tensor([0.5], device=dev)).clamp(0, 1)
        cells.append(('s%.2f_c%d' % (sh, int(cp)), o))
    m.shape_scale = 1.0
    m.alpha_composite = False

    def to_img(t):
        return (t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    ims = [to_img(t) for _, t in cells]
    h, w = ims[0].shape[:2]
    ncol = 4
    nrow = (len(ims) + ncol - 1) // ncol
    canvas = np.zeros((nrow * (h + 20), ncol * w, 3), np.uint8)
    for i, im in enumerate(ims):
        r, c = i // ncol, i % ncol
        canvas[r * (h + 20):r * (h + 20) + h, c * w:(c + 1) * w] = im
    Image.fromarray(canvas).save(OUT / ('%s_gap%d_sweep.png' % (clip, G)))
    # zoomed crops around the largest anchor difference
    with torch.inference_mode():
        d = (a - b).abs().mean(1)[0]
        d = F.avg_pool2d(d[None, None], 31, 1, 15)[0, 0]
        cy, cx = np.unravel_index(int(d.argmax()), d.shape)
    bs, S = 120, 4
    y0 = max(0, min(h - bs, int(cy) - bs // 2))
    x0 = max(0, min(w - bs, int(cx) - bs // 2))
    zc = []
    for im in ims:
        c_ = Image.fromarray(im[y0:y0 + bs, x0:x0 + bs]).resize(
            (bs * S, bs * S), Image.NEAREST)
        zc.append(np.array(c_))
    zh = zc[0].shape[0]
    zcanvas = np.zeros((zh, len(zc) * zh, 3), np.uint8)
    for i, z in enumerate(zc):
        zcanvas[:, i * zh:(i + 1) * zh] = z
    Image.fromarray(zcanvas).save(OUT / ('%s_gap%d_zoom.png' % (clip, G)))
    print('%-11s labels: %s' % (clip, ' | '.join(n for n, _ in cells)))
    print('%-11s crop at (%d,%d) size %d x%d' % ('', x0, y0, bs, S))


for clip, L in SEGS[:2]:
    grid(clip, L)
print('done ->', OUT)
