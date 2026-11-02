"""Which input-only cue actually predicts the right endpoint?

The alpha-router failed twice: alpha stays at 0.5 even when fitted directly on
cached features with a strong lr. So the 6 input channels do not identify which
endpoint is correct. This probe measures candidate cues against the ORACLE pick
(min |c - T|), on top-20% motion pixels:

  grad      pick the endpoint with more local gradient energy
  xmodal    pick the endpoint where the visible warp and the infrared warp
            agree spatially: |Y(w) - i| smaller
  fb        pick the endpoint with lower forward-backward flow error
  render    pick the endpoint closer to the render

Each cue is also evaluated after box-smoothing at 5/9/17/33 px. If agreement
rises with scale, the decision is a REGION decision and a router needs a large
receptive field (or a coarse alpha grid) -- a 3x3 stack cannot see it.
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
SCALES = [0, 5, 9, 17, 33]
CUES = ['grad', 'xmodal', 'fb', 'render']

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


def box(x, sc):
    k = torch.ones(1, 1, sc, sc, device=dev)
    return F.conv2d(F.pad(x, (sc // 2,) * 4, mode='reflect'), k)


acc = {}
err = {}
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

    e0 = (c0 - Ty).abs(); e1 = (c1 - Ty).abs()
    oracle0 = (e0 <= e1)
    avg = 0.5 * (c0 + c1)

    def gmag(x):
        gy = torch.zeros_like(x); gx = torch.zeros_like(x)
        gy[..., 1:, :] = (x[..., 1:, :] - x[..., :-1, :]).abs()
        gx[..., :, 1:] = (x[..., :, 1:] - x[..., :, :-1]).abs()
        return F.conv2d((gx + gy), kb, padding=2)

    cues = {
        'grad': gmag(c0) - gmag(c1),
        'xmodal': (torch.abs(luma(WN) - IN[:, 0:1])
                   - torch.abs(luma(W0) - I0[:, 0:1])),
        'fb': (flow_warp(f01, f10) + f10).norm(dim=1, keepdim=True)
              - (flow_warp(f10, f01) + f01).norm(dim=1, keepdim=True),
        'render': (c1 - oy).abs() - (c0 - oy).abs(),
    }

    for k in CUES:
        for sc in SCALES:
            ss = box(cues[k], sc) if sc > 0 else cues[k]
            pick0 = ss >= 0
            key = '%s@%d' % (k, sc)
            acc.setdefault(key, []).append(
                (pick0 == oracle0).float()[msk].mean().item())
            err.setdefault(key, []).append(
                (torch.where(pick0, c0, c1) - Ty).abs()[msk].mean().item())

    for sc in SCALES[1:]:
        o = oracle0.float()
        smo = box(o, sc) / (sc * sc)
        acc.setdefault('_coh@%d' % sc, []).append(
            ((smo > 0.5) == oracle0).float()[msk].mean().item())

    acc.setdefault('_base', []).append((avg - Ty).abs()[msk].mean().item())
    acc.setdefault('_oracle', []).append(torch.minimum(e0, e1)[msk].mean().item())

print('===== agreement with the oracle endpoint (0.500 = coin flip) =====')
print('  %-12s %8s %10s' % ('cue@scale', 'agree', 'e_pick'))
for k in CUES:
    for sc in SCALES:
        key = '%s@%d' % (k, sc)
        print('  %-12s %7.1f%% %10.4f'
              % (key, float(np.mean(acc[key])) * 100, float(np.mean(err[key]))))
print()
for sc in SCALES[1:]:
    print('  oracle spatial coherence @%2d px: %.1f%%  (ceiling of a region rule)'
          % (sc, float(np.mean(acc['_coh@%d' % sc])) * 100))
print()
print('  reference: e_avg = %.4f   e_oracle_pick = %.4f'
      % (float(np.mean(acc['_base'])), float(np.mean(acc['_oracle']))))
