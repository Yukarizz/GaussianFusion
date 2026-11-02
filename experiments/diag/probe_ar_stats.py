"""Did the endpoint alpha-router actually learn the right blend?

The router predicts a per-pixel weight a in [0,1] with
    base = maxY(a*W0 + (1-a)*WN, a*I0 + (1-a)*IN)
so a=0.5 is the old (ghosted) average and a in {0,1} commits to one endpoint.

On the top-20% motion pixels we compare, all against the true middle-frame
target Ty = max(Y(GT), IR(GT)):

  e_avg      always average (a=0.5)          <- where every L1 run converges
  e_wta      always pick the closer endpoint
  e_star     the CLOSED-FORM best mix a*     <- upper bound of this family
  e_mix      the LEARNED a                   <- what we actually show
  e_out      the full model output

If e_mix is close to e_star and well below e_avg, the router works and the
remaining gap is synthesis, not selection. If e_mix stays at e_avg, the router
collapsed back to averaging and the supervision needs fixing.

Run: python experiments/diag/probe_ar_stats.py --model save/run_ar_v1/epoch_3.pth \
        --config configs/train/train-m3svd-ar.yaml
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
ap.add_argument('--model', default='save/run_ar_v1/epoch_3.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-ar.yaml')
ap.add_argument('--gpu', default='1')
ap.add_argument('--crop', default='320,256')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg["model"]).to(dev)
    d = torch.load(ckpt, map_location="cpu")
    sd = d["model"] if isinstance(d, dict) and "model" in d else d
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    inc = m.load_state_dict(sd, strict=False)
    if inc.missing_keys:
        print('[warn] missing keys:', inc.missing_keys[:6])
    m.eval()
    return m


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


m = load(args.config, args.model)
tau_t = torch.tensor([0.5], device=dev)

rows = []
alphas = []
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB"))
    A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)
    IG = ld(IR / v / f[L + 4].name)

    mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
    ky = torch.ones(1, 1, CH // 8, CW // 8)
    sm = F.conv2d(mo[None], ky)
    idx = sm.flatten().argmax().item()
    cy, cx = divmod(idx, sm.shape[-1])
    y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
    x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
    sl = (slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

    Ac = A[sl].unsqueeze(0).to(dev); Bc = B[sl].unsqueeze(0).to(dev)
    Gc = G[sl].unsqueeze(0).to(dev)
    IAc = IA[sl].unsqueeze(0).to(dev); IBc = IB[sl].unsqueeze(0).to(dev)
    IGc = IG[sl].unsqueeze(0).to(dev)

    with torch.inference_mode():
        out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau_t).clamp(0, 1)
        cache = m.get_alpha_router()
        f01 = m.spynet(Ac, Bc)
        f10 = m.spynet(Bc, Ac)
        W0 = flow_warp(Ac, -0.5 * f01)
        WN = flow_warp(Bc, -0.5 * f10)
        I0 = flow_warp(IAc, -0.5 * f01)
        IN = flow_warp(IBc, -0.5 * f10)

    c0 = torch.max(luma(W0), I0[:, 0:1])
    c1 = torch.max(luma(WN), IN[:, 0:1])
    Ty = torch.max(luma(Gc), IGc[:, 0:1])
    oy = luma(out)

    ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
    msk = (ab > torch.quantile(ab.flatten(), 0.80))

    avg = 0.5 * (c0 + c1)
    e0 = (c0 - Ty).abs(); e1 = (c1 - Ty).abs()
    pick = torch.where(e0 <= e1, c0, c1)

    dc = c1 - c0
    a_star = (((Ty - c0) * dc) / (dc * dc + 1e-4)).clamp(0, 1)

    if cache is not None:
        a = cache[0]
        if a.shape[-2:] != c0.shape[-2:]:
            a = F.interpolate(a, size=c0.shape[-2:], mode='bilinear', align_corners=False)
    else:
        a = torch.full_like(c0, 0.5)
        print('[warn] no router cache -> alpha assumed 0.5')

    mix = a * c1 + (1 - a) * c0
    mix_star = a_star * c1 + (1 - a_star) * c0

    alphas.append(a[msk])
    r = dict(
        clip=v,
        e_avg=(avg - Ty).abs()[msk].mean().item(),
        e_wta=(pick - Ty).abs()[msk].mean().item(),
        e_star=(mix_star - Ty).abs()[msk].mean().item(),
        e_mix=(mix - Ty).abs()[msk].mean().item(),
        e_out=(oy - Ty).abs()[msk].mean().item(),
        a_mean=a[msk].mean().item(),
        a_std=a[msk].std().item(),
        a_ext=((a < 0.1) | (a > 0.9)).float()[msk].mean().item(),
        a_mid=((a > 0.4) & (a < 0.6)).float()[msk].mean().item(),
        a_err=(a - a_star).abs()[msk].mean().item(),
        star_ext=((a_star < 0.1) | (a_star > 0.9)).float()[msk].mean().item(),
    )
    rows.append(r)
    print("%-12s a=%4.2f+-%4.2f ext=%4.0f%% mid=%4.0f%% | e_avg=%.4f e_wta=%.4f "
          "e_star=%.4f e_mix=%.4f e_out=%.4f"
          % (v, r['a_mean'], r['a_std'], r['a_ext'] * 100, r['a_mid'] * 100,
             r['e_avg'], r['e_wta'], r['e_star'], r['e_mix'], r['e_out']))

k = ['e_avg', 'e_wta', 'e_star', 'e_mix', 'e_out', 'a_mean', 'a_std',
     'a_ext', 'a_mid', 'a_err', 'star_ext']
print("\n===== top-20%% motion pixels, %d clips =====" % len(SEGS))
for key in k:
    print("  %-8s %8.4f" % (key, float(np.mean([r[key] for r in rows]))))
print("\n  gain of learned mix over always-average: %+.4f (%.1f%%)"
      % (np.mean([r['e_mix'] - r['e_avg'] for r in rows]),
         100 * (np.mean([r['e_mix'] for r in rows])
                / np.mean([r['e_avg'] for r in rows]) - 1)))
print("  closed-form a* over always-average:      %+.4f (%.1f%%)"
      % (np.mean([r['e_star'] - r['e_avg'] for r in rows]),
         100 * (np.mean([r['e_star'] for r in rows])
                / np.mean([r['e_avg'] for r in rows]) - 1)))
A = torch.cat(alphas).flatten()
hist = torch.histc(A.float(), bins=10, min=0, max=1)
print("\n  alpha histogram (0 -> 1):", " ".join("%.0f" % (h / hist.sum() * 100)
                                              for h in hist))
