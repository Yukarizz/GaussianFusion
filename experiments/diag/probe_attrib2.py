"""Two calibration questions raised by probe_attrib.py.

(1) Oracle-flow row came out worse than the naive warp (17.0 dB), which cannot be
    true physics -- it is a sign-convention bug. flow_warp(x, -0.5*f01) moves x
    to the middle, and f01 = spynet(A,B). So the GT-anchored flow must also be
    negated: warp(A, -spynet(A,G)). This script evaluates all four conventions
    and keeps the best one, so the reported "flow ceiling" is honest.

(2) Modality alignment measured on the whole frame gave ~1 px, but whole-frame
    |grad| correlation is weak (thermal edges != visible edges). Re-measure the
    shift inside the moving-object box, where both modalities have a real shared
    edge, and report how much the fused target would change under that shift.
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

names = ['naive', 'oracle_-1', 'oracle_-0.5', 'oracle_+1', 'oracle_+0.5']
res = {k: [] for k in names}
align = []

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    # object box: bounding box of the top-1% motion pixels, padded 20 px
    thr = torch.quantile(dd.flatten(), 0.99)
    ys, xs = torch.where((dd > thr)[0, 0])
    H, W = dd.shape[-2:]
    y0, y1 = max(int(ys.min()) - 20, 0), min(int(ys.max()) + 20, H)
    x0, x1 = max(int(xs.min()) - 20, 0), min(int(xs.max()) + 20, W)

    # ---- alignment inside the object box, on Y and on |grad| ----
    best = (-9e9, 0, 0)
    yv, yi = ychan(a)[0, 0], ychan(ia)[0, 0]
    for dy in range(-6, 7):
        for dx in range(-6, 7):
            o = torch.roll(yi, shifts=(dy, dx), dims=(0, 1))[y0:y1, x0:x1]
            t = yv[y0:y1, x0:x1]
            o = (o - o.mean()) / (o.std() + 1e-6)
            t = (t - t.mean()) / (t.std() + 1e-6)
            c = (o * t).mean().item()
            if c > best[0]:
                best = (c, dy, dx)
    corr, ady, adx = best
    # how much would that shift change the fused target, inside the object box?
    Tsh = ftgt(a, torch.roll(ia, shifts=(ady, adx), dims=(2, 3)))
    dT = (T - Tsh).abs()[0, :, y0:y1, x0:x1].mean().item()
    align.append((v, ady, adx, corr, dT, x1 - x0, y1 - y0))

    with torch.inference_mode():
        f01, f10 = m.spynet(a, b), m.spynet(b, a)
        fAm, fBm = m.spynet(a, g), m.spynet(b, g)
        combos = {
            'naive': (-0.5 * f01, -0.5 * f10),
            'oracle_-1': (-fAm, -fBm),
            'oracle_-0.5': (-0.5 * fAm, -0.5 * fBm),
            'oracle_+1': (fAm, fBm),
            'oracle_+0.5': (0.5 * fAm, 0.5 * fBm),
        }
        for k, (fa, fb) in combos.items():
            W = ftgt(0.5 * flow_warp(a, fa) + 0.5 * flow_warp(b, fb),
                     0.5 * flow_warp(ia, fa) + 0.5 * flow_warp(ib, fb))
            eg = (W - g).abs().mean(dim=1, keepdim=True)
            eb = (W - blend).abs().mean(dim=1, keepdim=True)
            res[k].append(((eb < eg)[mot].float().mean().item() * 100,
                           (-10 * torch.log10(((W - g) ** 2).mean())).item()))

print('%-14s %8s %9s' % ('flow used for the warp', 'ghost%', '->GT'))
print('-' * 34)
for k in names:
    r = np.array(res[k]).mean(axis=0)
    print('%-14s %7.1f%% %9.3f' % (k, r[0], r[1]))
print()
print('alignment inside the moving-object box (Y channel, +/-6 px):')
for v, dy, dx, c, dT, w, h in align:
    print('  %-11s shift dy=%+d dx=%+d  corr=%.3f  |dT|=%.4f  box=%dx%d'
          % (v, dy, dx, c, dT, w, h))
print('  median |shift| = %.1f px ; median |dT| = %.4f'
      % (float(np.median([abs(s[1]) + abs(s[2]) for s in align])),
         float(np.median([s[4] for s in align]))))
