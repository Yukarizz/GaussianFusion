"""Where is the ghost floor?  ghost% of the model, the blend, the best routing,
and the ORACLE pick -- all under the same ghost definition.

ghost% here = P(|out - blend| < |out - GT|), i.e. the output is closer to the
ghosted average than to the ground truth. It is measured on the motion mask and
on the full crop, and always next to sharp_mot so a blurry output cannot win the
comparison by cheating.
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
ap.add_argument('--eps', type=float, default=0.15)
ap.add_argument('--scale', type=int, default=9)
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]

cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

luma = lambda x: 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
tau_t = torch.tensor([0.5], device=dev)
box = lambda x, sc: F.conv2d(F.pad(x, (sc // 2,) * 4, mode='reflect'),
                            torch.ones(1, 1, sc, sc, device=dev))


def gstats(x, msk):
    """gradient energy ratio proxy, same spirit as sharp_mot."""
    gy = torch.zeros_like(x); gx = torch.zeros_like(x)
    gy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs()
    gx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs()
    g = (gx + gy)
    return g[msk].mean().item()


res = {k: {'g_mot': [], 'g_all': [], 'sharp': []}
       for k in ['model', 'blend', 'oracle', 'shrink']}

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
    blend = 0.5 * (c0 + c1)

    ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
    msk = (ab > torch.quantile(ab.flatten(), 0.80))

    e0 = (c0 - Ty).abs(); e1 = (c1 - Ty).abs()
    pick = torch.where(e0 <= e1, c0, c1)

    s = box((c1 - oy).abs() - (c0 - oy).abs(), args.scale)
    shr = (0.5 + args.eps * torch.sign(s)) * c0 + (0.5 - args.eps * torch.sign(s)) * c1

    cand = dict(model=oy, blend=blend, oracle=pick, shrink=shr)
    for k, y in cand.items():
        gm = (y - blend).abs() < (y - Ty).abs()
        res[k]['g_mot'].append(gm[msk].float().mean().item())
        res[k]['g_all'].append(gm.float().mean().item())
        res[k]['sharp'].append(gstats(y, msk) / (gstats(Ty, msk) + 1e-8))

print('===== ghost floor on the 5 clips (ghost%% = closer to blend than to GT) =====')
print('  %-8s %10s %10s %10s' % ('variant', 'ghost_mot', 'ghost_all', 'sharp_mot'))
for k in ['model', 'blend', 'shrink', 'oracle']:
    print('  %-8s %9.1f%% %9.1f%% %10.3f'
          % (k, np.mean(res[k]['g_mot']) * 100, np.mean(res[k]['g_all']) * 100,
             np.mean(res[k]['sharp'])))
print()
print('  oracle = per-pixel min |c - T| between the two endpoint warps (not available')
print('  at test time). The gap oracle -> model is what routing could in principle')
print('  recover; the residual oracle ghost is what no routing can ever remove.')
