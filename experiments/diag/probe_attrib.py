"""Attribution probe: where does the ghost actually come from?

Four candidate culprits, each with a measurable signature:

  (1) the Gaussian representation   -> a 0-parameter warp-average WITHOUT any
                                       Gaussians should already show the ghost
  (2) optical-flow accuracy         -> replacing SpyNet flow with GT-middle-frame
                                       flow (oracle) should remove most of it
  (3) visible/infrared alignment    -> a global shift between the two modalities
  (4) data quantity                 -> an in-sample fit cannot be limited by data
                                       (already tested: fit_ar_head saturates)

Rows reported on the same 5 large-motion clips and the same protocol as
probe_compare.py:
    frameblend   0.5*(V0 + VN)                     pure double exposure
    warpT        max-Y fusion of the two warps, averaged   (0 parameters)
    warpT_gtflow same, but flow replaced by GT-mid-frame flow
    fres_v1      the trained model
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--gpu', default='0')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def ychan(x):
    return kornia.color.rgb_to_ycbcr(x)[:, 0:1]


cfg = yaml.safe_load(open(args.cfg))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.ckpt, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

tau = torch.tensor([0.5], device=dev)
rows = {k: [] for k in ('frameblend', 'warpT', 'warpT_gtflow', 'fres_v1')}
shifts = []

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    sta = dd < torch.quantile(dd.flatten(), 0.50)

    # ---- modality alignment: best integer shift of |grad| Y(vis) vs Y(ir) ----
    gv, gi = gmap(ychan(a))[0, 0], gmap(ychan(ia))[0, 0]
    gv = (gv - gv.mean()) / (gv.std() + 1e-6)
    gi = (gi - gi.mean()) / (gi.std() + 1e-6)
    best = (-9e9, 0, 0)
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            o = torch.roll(gi, shifts=(dy, dx), dims=(0, 1))
            c = (gv * o)[10:-10, 10:-10].mean().item()
            if c > best[0]:
                best = (c, dy, dx)
    shifts.append((v, best[1], best[2], best[0]))

    with torch.inference_mode():
        f01 = m.spynet(a, b)
        f10 = m.spynet(b, a)
        W0v, WNv = flow_warp(a, -0.5 * f01), flow_warp(b, -0.5 * f10)
        W0i, WNi = flow_warp(ia, -0.5 * f01), flow_warp(ib, -0.5 * f10)
        warpT = ftgt(0.5 * W0v + 0.5 * WNv, 0.5 * W0i + 0.5 * WNi)
        # oracle: flow measured against the GT middle frame itself
        fAm = m.spynet(a, g)
        fBm = m.spynet(b, g)
        W0v_o, WNv_o = flow_warp(a, fAm), flow_warp(b, fBm)
        W0i_o, WNi_o = flow_warp(ia, fAm), flow_warp(ib, fBm)
        warpT_o = ftgt(0.5 * W0v_o + 0.5 * WNv_o, 0.5 * W0i_o + 0.5 * WNi_o)
        out = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)

    for name, o in (('frameblend', blend), ('warpT', warpT),
                    ('warpT_gtflow', warpT_o), ('fres_v1', out)):
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        rows[name].append(((eb < eg)[mot].float().mean().item() * 100,
                           gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                           gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
                           (-10 * torch.log10(((o - g) ** 2).mean())).item(),
                           (-10 * torch.log10(((o - T) ** 2).mean())).item()))

print('%-14s %8s %10s %10s %8s %8s' % ('row', 'ghost%', 'sharp_mot', 'sharp_sta', '->GT', '->tgt'))
print('-' * 64)
for k, r in rows.items():
    print('%-14s %7.1f%% %10.3f %10.3f %8.3f %8.3f' % (k, *np.array(r).mean(axis=0)))
print()
print('visible/infrared alignment (best |grad| correlation shift, px):')
for v, dy, dx, c in shifts:
    print('  %-11s dy=%+d dx=%+d  corr=%.3f' % (v, dy, dx, c))
print('  median |shift| = %.1f px' % float(np.median([abs(s[1]) + abs(s[2]) for s in shifts])))
