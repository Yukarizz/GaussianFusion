"""How much would visible/IR misalignment hurt the fused target?

Raw Y correlation between a thermal and a visible frame is meaningless (their
intensity mappings differ), which is why the previous attempt pinned at the
search boundary. Two interpretable measurements instead:

  (a) alignment on |grad| (edge structure IS shared) inside the car crop,
      contrast-normalised locally so a global intensity offset cannot bias it;
  (b) sensitivity: how much the fused target T = maxY(vis, ir) changes when the
      IR frame is shifted by a known amount. This bounds the damage of any
      residual misregistration, whatever its true value.
"""
import sys, argparse, torch, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms

ap = argparse.ArgumentParser()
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


def ncc2d(t, o):
    """Best shift of o onto t, on locally normalised |grad| patches."""
    best = (-9e9, 0, 0)
    for dy in range(-5, 6):
        for dx in range(-5, 6):
            oo = torch.roll(o, shifts=(dy, dx), dims=(0, 1))
            a = t - t.mean()
            b = oo - oo.mean()
            c = (a * b).sum() / (a.norm() * b.norm() + 1e-8)
            if c > best[0]:
                best = (c.item(), dy, dx)
    return best


shifts, sens = [], []
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    thr = torch.quantile(dd.flatten(), 0.99)
    ys, xs = torch.where((dd > thr)[0, 0])
    H, W = dd.shape[-2:]
    y0, y1 = max(int(ys.min()) - 10, 0), min(int(ys.max()) + 10, H)
    x0, x1 = max(int(xs.min()) - 10, 0), min(int(xs.max()) + 10, W)
    # 64x64 crop centred on the densest motion, both modalities on |grad|
    cy, cx = int(ys.float().mean()), int(xs.float().mean())
    cy, cx = min(max(cy, 32), H - 32), min(max(cx, 32), W - 32)
    gv = gmap(ychan(a))[0, 0, cy - 32:cy + 32, cx - 32:cx + 32]
    gi = gmap(ychan(ia))[0, 0, cy - 32:cy + 32, cx - 32:cx + 32]
    c, dy, dx = ncc2d(gv, gi)
    shifts.append((v, dy, dx, c))

    T = ftgt(a, ia)
    for d in (0, 1, 2, 3):
        Tsh = ftgt(a, torch.roll(ia, shifts=(d, 0), dims=(2, 3)))
        dT = (T - Tsh).abs()[0, :, y0:y1, x0:x1].mean().item()
        sens.append((d, dT, (T - Tsh).abs().mean().item()))

print('alignment on |grad| inside a 64x64 crop centred on the moving object:')
for v, dy, dx, c in shifts:
    print('  %-11s best shift dy=%+d dx=%+d   ncc=%.3f' % (v, dy, dx, c))
print('  median |shift| = %.1f px'
      % float(np.median([abs(s[1]) + abs(s[2]) for s in shifts])))

print('\ntarget sensitivity to an IR shift of d px (|dT| on Y):')
for d in (0, 1, 2, 3):
    rows = [s for s in sens if s[0] == d]
    print('  d=%d px : object-box |dT|=%.4f   whole-frame |dT|=%.4f'
          % (d, np.mean([r[1] for r in rows]), np.mean([r[2] for r in rows])))
