"""Is the ghosting caused by MISSING information, or by FAILED retrieval?

Framing to test. On the ~12% of moving pixels where both endpoint warps are
wrong, the user's hypothesis is: "that region never appeared at either
endpoint, the content simply does not exist in the input".

Alternative hypothesis: the content DOES exist in at least one endpoint (rigid
motion means every surface visible in the middle frame is visible in frame 0 or
frame N, modulo occlusion), but the warp fails to retrieve it -- because
forward splatting averages several source pixels into one target pixel without
any z-order, so an occluded surface gets blended with the visible one. That
blend IS the semi-transparency.

Test (information availability, NOT an algorithm):
  for each double-wrong moving pixel p, search a (+-R) window in V0 and in VN
  for the 5x5 patch that best matches the GT middle-frame patch centred at p.
  If the best match is much better than the current warp output, the
  information was present locally and the warp destroyed it.

This uses GT to drive the SEARCH, so it is an upper bound on retrievability --
an oracle, not something trainable. Its only job is to separate "absent" from
"unretrieved".
"""
import sys, argparse, torch, yaml, numpy as np, kornia
import torch.nn.functional as F
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--radius', type=int, default=12)
ap.add_argument('--patch', type=int, default=5)
ap.add_argument('--max_pix', type=int, default=4000)
ap.add_argument('--tau', type=float, default=0.08)
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def ych(x):
    return kornia.color.rgb_to_ycbcr(x)[:, 0:1]


cfg = yaml.safe_load(open(args.cfg))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.ckpt, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

P = args.patch // 2
R = args.radius
TAUS = [0.04, 0.08, 0.16]
rows = []
hist = {}

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)

    with torch.inference_mode():
        f01, f10 = m.spynet(a, b), m.spynet(b, a)
        wa = flow_warp(a, -0.5 * f01)
        wb = flow_warp(b, -0.5 * f10)
        vis_now = 0.5 * wa + 0.5 * wb          # current visible estimate at t=0.5
        # per-endpoint visible error: this is what "one warp is right" means
        e0v = (wa - g).abs().mean(dim=1, keepdim=True)[0, 0]
        e1v = (wb - g).abs().mean(dim=1, keepdim=True)[0, 0]
        e_now_px = (vis_now - g).abs().mean(dim=1)[0]          # RGB space, same as patches

    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot2 = dd > torch.quantile(dd.flatten(), 0.95)
    mot = mot2[0, 0]

    for tau in TAUS:
        two = (mot & (e0v > tau) & (e1v > tau))
        hist.setdefault(tau, []).append((two.sum().item() / max(mot.sum().item(), 1),
                                         two.sum().item() / two.numel()))

    # ---- information-availability test ----
    two = (mot & (e0v > args.tau) & (e1v > args.tau))
    H, W = two.shape
    yy, xx = torch.where(two)
    keep = (yy >= R + P) & (yy < H - R - P) & (xx >= R + P) & (xx < W - R - P)
    yy, xx = yy[keep], xx[keep]
    if yy.numel() < 50:
        continue
    if yy.numel() > args.max_pix:
        sel = torch.randperm(yy.numel(), device=yy.device)[:args.max_pix]
        yy, xx = yy[sel], xx[sel]
    N = yy.numel()
    flat = yy * W + xx

    gp = F.unfold(F.pad(g, (P,) * 4, mode='reflect'), args.patch)[0][:, flat]
    ga = F.unfold(F.pad(a, (P,) * 4, mode='reflect'), args.patch)[0]
    gb = F.unfold(F.pad(b, (P,) * 4, mode='reflect'), args.patch)[0]

    best = {}
    for tag, gu in (('V0', ga), ('VN', gb)):
        bd = torch.full((N,), 9.9, device=dev)
        for dy in range(-R, R + 1):
            for dx in range(-R, R + 1):
                idx = (yy + dy) * W + (xx + dx)
                d_ = (gu[:, idx] - gp).abs().mean(0)
                bd = torch.minimum(bd, d_)
        best[tag] = bd

    e_now = e_now_px[yy, xx]
    e_best = torch.minimum(best['V0'], best['VN'])
    # reference scale: how good is a SUCCESSFUL retrieval? take the pixels where
    # the plain warp already works (both endpoints within 0.04) as the yardstick
    goodpx = (mot & (e0v <= 0.04) & (e1v <= 0.04))
    e_ref = float((vis_now - g).abs().mean(dim=1)[0][goodpx].median()) if goodpx.sum() > 100 else 0.01

    rows.append(dict(
        clip=v, n=int(N),
        frac_two=float(N / max(mot.sum().item(), 1)),
        e_now=float(e_now.mean()), e_best=float(e_best.mean()), e_ref=e_ref,
        f_ok=float((e_best <= e_ref).float().mean()),
        f_ok2=float((e_best <= 2 * e_ref).float().mean()),
        f_hard=float((e_best > 2 * e_ref).float().mean()),
        gain=float((e_now.mean() - e_best.mean()) / max(e_now.mean(), 1e-6)),
    ))

print('===== how large is "both endpoint warps wrong" on moving pixels =====')
print('  %-6s %12s %10s' % ('tau', '% of moving', '% of frame'))
for tau in TAUS:
    r = np.array(hist[tau])
    print('  %-6.2f %11.1f%% %9.2f%%'
          % (tau, float((r[:, 0]).mean() * 100), float((r[:, 1]).mean() * 100)))
print()

print('===== can the GT content be found in the endpoints at all? =====')
print('  (e_ref = median error on pixels where the plain warp already works)')
print('  %-11s %5s %7s %7s %7s %8s %8s %8s'
      % ('clip', 'n', 'e_ref', 'e_now', 'e_best', '<=1x', '<=2x', '>2x'))
for r in rows:
    print('  %-11s %5d %7.4f %7.4f %7.4f %7.1f%% %7.1f%% %7.1f%%'
          % (r['clip'], r['n'], r['e_ref'], r['e_now'], r['e_best'],
             r['f_ok'] * 100, r['f_ok2'] * 100, r['f_hard'] * 100))
a_ = {k: np.mean([x[k] for x in rows]) for k in rows[0] if k != 'clip'}
print('  %-11s %5s %7.4f %7.4f %7.4f %7.1f%% %7.1f%% %7.1f%%'
      % ('MEAN', '', a_['e_ref'], a_['e_now'], a_['e_best'],
         a_['f_ok'] * 100, a_['f_ok2'] * 100, a_['f_hard'] * 100))
print()
print('  e_now  = |visible estimate - GT middle| where BOTH warps are wrong (tau=%.2f)' % args.tau)
print('  e_best = best 5x5 patch in V0/VN within +-%d px, GT-driven search (oracle)' % R)
print('  error reduction available = %.1f%%' % (a_['gain'] * 100))
print('  frac where retrieval reaches normal fidelity (<=1x e_ref) = %.1f%%' % (a_['f_ok'] * 100))
print('  frac where it reaches half that fidelity    (<=2x e_ref) = %.1f%%' % (a_['f_ok2'] * 100))
