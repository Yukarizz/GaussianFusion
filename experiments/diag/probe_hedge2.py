"""Dual-reference motion decomposition: is the motion gain real, or just "more visible"?

probe_hedge.py measured everything against the VISIBLE ground truth. That makes
any drift of the output towards the visible channel look like an accuracy win,
which is exactly the trap the first lambda_sel fell into (+4 dB ->gt, -4.65 dB
->tgt, motion RMSE "improved" 15%).

This probe reports BOTH references at once, on the top-20% motion pixels:

  T-reference  : Ty = max(Y(vis_gt), ir_gt), i.e. the training target's luma
  V-reference  : Vy = Y(vis_gt)

and both candidate sets, each fused exactly like the target:

  c0 = max(Y(warp(V0)), warp(I0))     c1 = max(Y(warp(VN)), warp(IN))
  avg = (c0 + c1) / 2                 wta = per-pixel oracle pick vs Ty

Reading the table:
  * T:e_out < T:e_avg          -> the network beats the trivial fused average
  * T:e_out improves while V:e_out improves much more -> drifted to visible
  * T:e_out improves proportionally -> genuinely committed to the right endpoint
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
ap.add_argument('--models', default='save/run_res_v1/epoch_6.pth:configs/train/train-m3svd-res.yaml')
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
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


tau = torch.tensor([0.5], device=dev)


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def rmse(a, b, msk=None):
    d = (a - b) ** 2
    if msk is None:
        return d.mean().sqrt().item()
    return d[msk.expand_as(d)].mean().sqrt().item()


HDR = ("%-12s | %7s %7s %7s | %7s %7s %7s | %6s %6s | %7s %7s"
       % ("clip", "T:e_out", "T:e_avg", "T:e_wta",
          "V:e_out", "V:e_avg", "V:e_wta", "hedge", "pick", "L1_toT", "L1_toV"))

for spec in args.models.split(','):
    ck, cfgp = spec.split(':')
    try:
        m = load(cfgp, ck)
    except Exception as e:
        print("%s LOAD FAILED: %s" % (ck, str(e)[:80]))
        continue
    print("\n===== %s =====" % Path(ck).parent.name)
    print(HDR)

    acc = []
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
            out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            f01 = m.spynet(Ac, Bc)
            f10 = m.spynet(Bc, Ac)
            W0 = flow_warp(Ac, -0.5 * f01)
            WN = flow_warp(Bc, -0.5 * f10)
            I0 = flow_warp(IAc, -0.5 * f01)
            IN = flow_warp(IBc, -0.5 * f10)

        # the two fused endpoint candidates + the two references, all in luma
        c0 = torch.max(luma(W0), I0[:, 0:1])
        c1 = torch.max(luma(WN), IN[:, 0:1])
        avg = 0.5 * (c0 + c1)
        Ty = torch.max(luma(Gc), IGc[:, 0:1])
        Vy = luma(Gc)
        oy = luma(out)

        ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
        msk = (ab > torch.quantile(ab.flatten(), 0.80))

        dT0 = (c0 - Ty) ** 2
        dT1 = (c1 - Ty) ** 2
        wtaT = torch.where(dT0 < dT1, c0, c1)
        dV0 = (luma(W0) - Vy) ** 2
        dV1 = (luma(WN) - Vy) ** 2
        wtaV = torch.where(dV0 < dV1, luma(W0), luma(WN))

        row = [rmse(oy, Ty, msk), rmse(avg, Ty, msk), rmse(wtaT, Ty, msk),
               rmse(oy, Vy, msk), rmse(avg, Vy, msk), rmse(wtaV, Vy, msk)]

        den = (c0 - c1)
        sel = den.abs() > 0.03
        a_px = ((oy - c1) * den) / (den * den).clamp(min=1e-6)
        selm = (sel & msk)
        if selm.sum() > 0:
            av = a_px[selm]
            hedge = ((av > 0.4) & (av < 0.6)).float().mean().item() * 100
            pick = ((av < 0.2) | (av > 0.8)).float().mean().item() * 100
        else:
            hedge = pick = float('nan')

        l1t = (oy - Ty).abs().mean().item()
        l1v = (oy - Vy).abs().mean().item()

        print("%-12s | %7.4f %7.4f %7.4f | %7.4f %7.4f %7.4f | %6.1f %6.1f | %7.4f %7.4f"
              % (v, row[0], row[1], row[2], row[3], row[4], row[5],
                 hedge, pick, l1t, l1v))
        acc.append(row + [hedge, pick, l1t, l1v])

    r = np.array(acc).mean(axis=0)
    print("%-12s | %7.4f %7.4f %7.4f | %7.4f %7.4f %7.4f | %6.1f %6.1f | %7.4f %7.4f  <== MEAN"
          % tuple(["MEAN"] + list(r)))
    del m
    torch.cuda.empty_cache()
