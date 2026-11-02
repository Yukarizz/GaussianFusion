"""Soft (shrunk) routing: the right way to use a marginally-informative cue.

Hard picking loses to 0.5*w0+0.5*wN even at 54% cue accuracy. The reason is not
that the cue is useless -- it is that the two warps' errors are ANTI-correlated:
when c0 overshoots T and c1 undershoots it, the average cancels both. A hard
pick throws that cancellation away and pays double error on the 46% wrong picks.

So the correct form is a SHRUNK decision:

    alpha = 0.5 + eps * d,     d = sign(cue) in {-1,+1}
    out   = alpha * c0 + (1 - alpha) * c1

eps = 0 keeps full cancellation (identical to the average), eps = 0.5 is a hard
pick. Sweep eps and find where the per-pixel error and ghost% bottom out. This
needs no training at all: if eps* > 0 wins, it is free performance, and it tells
us the exact shrink the router head should have learned (and did not).

Also tests a per-pixel adaptive shrink eps = eps_max * min(|s|/q90(s), 1), which
is the deployable version when cue margins are heterogeneous.
"""
import sys, argparse, torch, yaml, numpy as np
sys.path.insert(0, ".")
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='save/run_fres_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-fres.yaml')
ap.add_argument('--crop', default='320,256')
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]
RULES = [('render', 9), ('render', 17), ('xmodal', 5), ('grad', 9)]
EPS = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]

cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

luma = lambda x: 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
kb = torch.ones(1, 1, 5, 5, device=dev) / 25.0
tau_t = torch.tensor([0.5], device=dev)
box = lambda x, sc: F.conv2d(F.pad(x, (sc // 2,) * 4, mode='reflect'),
                            torch.ones(1, 1, sc, sc, device=dev))


def gmag(x):
    gy = torch.zeros_like(x); gx = torch.zeros_like(x)
    gy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs()
    gx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs()
    return F.conv2d((gx + gy), kb, padding=2)


err = {('%s@%d' % r, e): [] for r in RULES for e in EPS}
gho = {('%s@%d' % r, e): [] for r in RULES for e in EPS}
adapt = {(r, e): [] for r in [('%s@%d' % q) for q in RULES] for e in EPS}
base = dict(e=[], g=[])

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB"))
    A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
    IG = ld(IR / v / f[L + 4].name)

    mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
    sm = F.conv2d(mo[None], torch.ones(1, 1, CH // 8, CW // 8))
    idx = sm.flatten().argmax().item()
    cy, cx = divmod(idx, sm.shape[-1])
    y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
    x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
    sl = (slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

    Ac = A[sl][None].to(dev); Bc = B[sl][None].to(dev); Gc = G[sl][None].to(dev)
    IAc = IA[sl][None].to(dev); IBc = IB[sl][None].to(dev); IGc = IG[sl][None].to(dev)

    with torch.inference_mode():
        out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)
        f01 = m.spynet(Ac, Bc); f10 = m.spynet(Bc, Ac)
        W0 = flow_warp(Ac, -0.5 * f01); WN = flow_warp(Bc, -0.5 * f10)
        I0 = flow_warp(IAc, -0.5 * f01); IN = flow_warp(IBc, -0.5 * f10)

    c0 = torch.max(luma(W0), I0[:, 0:1])
    c1 = torch.max(luma(WN), IN[:, 0:1])
    Ty = torch.max(luma(Gc), IGc[:, 0:1])
    oy = luma(out)

    ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
    msk = (ab > torch.quantile(ab.flatten(), 0.80))

    avg = 0.5 * (c0 + c1)
    e_avg = (avg - Ty).abs()
    base['e'].append(e_avg[msk].mean().item())
    base['g'].append((e_avg < (oy - Ty).abs())[msk].float().mean().item())

    cues = {
        ('render', 9): box((c1 - oy).abs() - (c0 - oy).abs(), 9),
        ('render', 17): box((c1 - oy).abs() - (c0 - oy).abs(), 17),
        ('xmodal', 5): box(torch.abs(luma(WN) - IN[:, 0:1])
                           - torch.abs(luma(W0) - I0[:, 0:1]), 5),
        ('grad', 9): box(gmag(c0) - gmag(c1), 9),
    }

    for key, s in cues.items():
        name = '%s@%d' % key
        dsign = torch.sign(s)
        q90 = torch.quantile(s.abs().flatten(), 0.90) + 1e-8
        conf = (s.abs() / q90).clamp(0, 1)
        for e in EPS:
            r = (0.5 + e * dsign) * c0 + (0.5 - e * dsign) * c1
            er = (r - Ty).abs()
            err[(name, e)].append(er[msk].mean().item())
            gho[(name, e)].append((er < e_avg)[msk].float().mean().item())
            ra = (0.5 + e * dsign * conf) * c0 + (0.5 - e * dsign * conf) * c1
            adapt[(name, e)].append(((ra - Ty).abs()[msk].mean().item()))

print('===== per-pixel error  |out - T|  (lower better).  eps=0 IS the average =====')
print('  eps    ' + ''.join('%11s' % ('%s@%d' % r) for r in RULES))
for e in EPS:
    print('  %.2f   ' % e + ''.join('%10.4f ' % np.mean(err[('%s@%d' % r, e)]) for r in RULES))
print('  reference: e_avg = %.4f   e_oracle_pick = 0.0735 (measured earlier)'
      % np.mean(base['e']))

print()
print('===== ghost% on motion mask: fraction where shrunk routing beats model =====')
print('  (0.5 average baseline would be ~50%% by construction of this comparison)')
print('  eps    ' + ''.join('%11s' % ('%s@%d' % r) for r in RULES))
for e in EPS:
    print('  %.2f   ' % e + ''.join('%10.1f%% ' % (np.mean(gho[('%s@%d' % r, e)]) * 100)
                                    for r in RULES))

print()
print('===== adaptive shrink eps*conf (margin-weighted), per-pixel error =====')
print('  eps    ' + ''.join('%11s' % ('%s@%d' % r) for r in RULES))
for e in EPS:
    print('  %.2f   ' % e + ''.join('%10.4f ' % np.mean(adapt[('%s@%d' % r, e)]) for r in RULES))
