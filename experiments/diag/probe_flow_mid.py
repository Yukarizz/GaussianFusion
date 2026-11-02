"""How much of the ghosting is flow error that the residual head can still fix?

The alpha route is dead (no input-only cue beats 55% agreement, and direct
fitting on cached features saturates at -9.6% in-sample). The remaining and
physically real mechanism is geometric: the base warp uses
    d0 = -(tau*flow_01 + res_0)
where res_0 should equal F_Amid - tau*flow_01 (up to ~6 px). The residual head
was reported stuck at |res| ~ 0.8 px, which at a car edge turns a step into a
3-px ramp -- exactly the "semi-transparent" look.

This probe measures, on top-20% motion pixels, in luma:
    |tgt|      magnitude of the required correction
    |res|      magnitude the model actually predicts
    |res-tgt|  remaining residual error
and the resulting warp error against GT:
    e_naive    warp with tau*flow_01 only        (no correction)
    e_res      warp with tau*flow_01 + res       (what the model shows)
    e_oracle   warp with the true F_Amid         (ceiling of this route)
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
ap.add_argument('--gpu', default='0')
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
OFFS = [0, 12, 24]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]

cfg = yaml.safe_load(open(args.config))
m = models.make(cfg['model']).to(dev)
d = torch.load(args.model, map_location='cpu')
sd = d['model'] if isinstance(d, dict) and 'model' in d else d
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
inc = m.load_state_dict(sd, strict=False)
print('missing:', [k for k in inc.missing_keys][:6])
m.eval()

luma = lambda x: 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
tau_t = torch.tensor([0.5], device=dev)

rows = []
for v, L0 in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB"))
    for off in OFFS:
        L = min(L0 + off, len(f) - 9)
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
            if hasattr(m, 'arm_flow_selfsup'):
                m.arm_flow_selfsup()
            m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau_t)
            cache = getattr(m, '_flow_cache', None)
            f01 = m.spynet(Ac, Bc)
            fmid = m.spynet(Ac, Gc)          # the privileged target direction
            if cache is not None:
                res0 = cache[2][:, 0:2]
            else:
                res0 = None

        Ty = torch.max(luma(Gc), IGc[:, 0:1])
        ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
        msk = (ab > torch.quantile(ab.flatten(), 0.80))

        tgt0 = fmid - 0.5 * f01
        if res0 is None:
            print('  [warn] no flow cache')
            continue
        if res0.shape[-2:] != f01.shape[-2:]:
            res0 = F.interpolate(res0, size=f01.shape[-2:], mode='bilinear',
                                 align_corners=False)

        def warp_err(d):
            w = flow_warp(Ac, -d)
            if w.shape[-2:] != Ty.shape[-2:]:
                w = F.interpolate(w, size=Ty.shape[-2:], mode='bilinear',
                                  align_corners=False)
            return (luma(w) - Ty).abs()[msk].mean().item()

        r = dict(
            clip='%s+%d' % (v, off),
            tgt=tgt0.norm(dim=1, keepdim=True)[msk].mean().item(),
            res=res0.norm(dim=1, keepdim=True)[msk].mean().item(),
            err=(res0 - tgt0).norm(dim=1, keepdim=True)[msk].mean().item(),
            e_naive=warp_err(0.5 * f01),
            e_res=warp_err(0.5 * f01 + res0),
            e_oracle=warp_err(fmid),
        )
        rows.append(r)
        print('%-12s |tgt|=%5.2fpx |res|=%5.2fpx |res-tgt|=%5.2fpx | '
              'e_naive=%.4f e_res=%.4f e_oracle=%.4f'
              % (r['clip'], r['tgt'], r['res'], r['err'],
                 r['e_naive'], r['e_res'], r['e_oracle']))

print('\n===== mean over %d samples (top-20%% motion pixels) =====' % len(rows))
for k in ['tgt', 'res', 'err', 'e_naive', 'e_res', 'e_oracle']:
    print('  %-8s %8.4f' % (k, float(np.mean([r[k] for r in rows]))))
print('\n  res captures %.0f%% of the required correction; warp error closes %.0f%% '
      'of the naive->oracle gap'
      % (100 * np.mean([r['res'] for r in rows]) / max(np.mean([r['tgt'] for r in rows]), 1e-6),
         100 * (np.mean([r['e_naive'] for r in rows]) - np.mean([r['e_res'] for r in rows]))
         / max(np.mean([r['e_naive'] for r in rows]) - np.mean([r['e_oracle'] for r in rows]), 1e-6)))
