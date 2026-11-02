"""Does a smaller anchor interval shrink the unobserved region?

The 5 test clips interpolate f[L] and f[L+8] to get f[L+4]: 8 frames apart at
~30 fps, which on this data means a median flow of 11.6 px and cars moving
tens of pixels. Training used n_min = n_max = 8, so the model has only ever
seen that regime.

This probe treats the interval as a variable. For gap G in {2,4,6,8} it takes
(f[L], f[L+G]) and the true f[L+G/2], and reports:

    flow      median |flow| of the pair -- how much motion the model faces
    unobs     fraction of GT pixels that NEITHER warped endpoint matches
              (min(|c0-T|,|c1-T|) > tau). This is the "never observed" region
              that has to be invented; it is the number the whole ghosting
              argument rests on.
    ghost     ghost% of the model and of the privileged oracle pick, so the
              achievable floor can be compared across intervals
    ->gt      PSNR against the real middle frame

Everything is measured on the same fixed crop per clip (chosen once from the
gap-8 motion peak) so the regions are directly comparable across gaps.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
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
ap.add_argument('--gaps', default='2,4,6,8')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = (256, 320) if args.crop == "full" else [int(x) for x in args.crop.split(",")]
GAPS = [int(g) for g in args.gaps.split(',')]
TAUS = [0.04, 0.08, 0.16]


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return gx + gy


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()
tau = torch.tensor([0.5], device=dev)
luma = lambda x: kornia.color.rgb_to_ycbcr(x)[:, 0:1]

acc = {g: dict(flow=[], unobs={t: [] for t in TAUS}, band=[], ghost_m=[], ghost_o=[],
               sharp=[], gt_m=[], gt_o=[], e_avg=[], e_orc=[]) for g in GAPS}

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)

    # fixed crop: motion peak of the largest gap, reused for every gap
    a0, b0, g0 = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    mo = (g0 - 0.5 * (a0 + b0)).abs().mean(dim=1, keepdim=True)
    sm = F.conv2d(mo, torch.ones(1, 1, CH // 8, CW // 8, device=dev))
    idx = sm.flatten().argmax().item()
    cy, cx = divmod(idx, sm.shape[-1])
    y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
    x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
    if args.crop == 'full':
        sl = (slice(None), slice(None), slice(None), slice(None))
    else:
        sl = (slice(None), slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

    for G in GAPS:
        h = G // 2
        a, b, g = ld(f[L])[sl], ld(f[L + G])[sl], ld(f[L + h])[sl]
        ia, ib, ig = ld(IR / v / f[L].name)[sl], ld(IR / v / f[L + G].name)[sl], \
            ld(IR / v / f[L + h].name)[sl]

        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            f01 = m.spynet(a, b); f10 = m.spynet(b, a)
            W0 = flow_warp(a, -0.5 * f01); WN = flow_warp(b, -0.5 * f10)
            I0 = flow_warp(ia, -0.5 * f01); IN = flow_warp(ib, -0.5 * f10)

        c0 = ftgt(W0, I0); c1 = ftgt(WN, IN)
        T = ftgt(g, ig)
        blend = (0.5 * a + 0.5 * b).clamp(0, 1)
        dd = (g - blend).abs().mean(dim=1, keepdim=True)
        mot = dd > torch.quantile(dd.flatten(), 0.95)

        e0 = (c0 - T).abs().mean(1, keepdim=True)
        e1 = (c1 - T).abs().mean(1, keepdim=True)
        mn = torch.minimum(e0, e1)
        pick = torch.where(e0 <= e1, c0, c1)

        acc[G]['flow'].append(f01.norm(dim=1, keepdim=True).median().item())
        acc[G]['band'].append(mot.float().mean().item())
        for t in TAUS:
            acc[G]['unobs'][t].append((mn > t)[mot].float().mean().item())
        for k, y in [('ghost_m', o), ('ghost_o', pick)]:
            eg = (y - g).abs().mean(dim=1, keepdim=True)
            eb = (y - blend).abs().mean(dim=1, keepdim=True)
            acc[G][k].append((eb < eg)[mot].float().mean().item())
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        acc[G]['sharp'].append(gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8))
        for k, y in [('gt_m', o), ('gt_o', pick)]:
            acc[G][k].append((-10 * torch.log10(((y - g) ** 2).mean())).item())
        acc[G]['e_avg'].append((((0.5 * (c0 + c1)) - T).abs().mean(1, keepdim=True)[mot]).mean().item())
        acc[G]['e_orc'].append(mn[mot].mean().item())

print('===== anchor interval sweep (same crop per clip, 5 clips) =====')
print('  gap  |flow|px   unobs@.04  @.08  @.16   ghost_model  ghost_oracle   sharp   ->gt_m  ->gt_orc   e_avg   e_orc')
for G in GAPS:
    d = acc[G]
    print('  %2d  %7.2f  %9.1f%% %5.1f%% %5.1f%%  %10.1f%% %12.1f%% %7.3f %7.3f %8.3f %7.4f %7.4f'
          % (G, np.mean(d['flow']),
             np.mean(d['unobs'][0.04]) * 100, np.mean(d['unobs'][0.08]) * 100,
             np.mean(d['unobs'][0.16]) * 100,
             np.mean(d['ghost_m']) * 100, np.mean(d['ghost_o']) * 100,
             np.mean(d['sharp']), np.mean(d['gt_m']), np.mean(d['gt_o']),
             np.mean(d['e_avg']), np.mean(d['e_orc'])))
print()
print('  unobs = share of the top-5%% motion band where NEITHER warped endpoint is')
print('  within tau of the true middle frame -- content that must be invented.')
print('  ghost_oracle = the floor for that interval; the model gap to it is what')
print('  routing/training could recover.')
