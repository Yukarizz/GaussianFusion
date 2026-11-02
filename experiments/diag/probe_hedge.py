"""Hedge vs choose: does the network average the two warped endpoints where it
should be picking one?

Restricted to the top-20% motion pixels (|V0 - VN| large) so the static
background cannot dilute the estimate.

  e_out   RMSE(out, GT)
  e_avg   RMSE(0.5*W0 + 0.5*WN, GT)          -- what the model looks like
  e_wta   RMSE(oracle per-pixel pick, GT)    -- if it chose instead
  e_w0 / e_wn   RMSE of each single warp
  e_orc   RMSE(warp(V0, oracle flow 0->mid), GT)   -- ceiling with GT flow
  hedge%  fraction of motion pixels whose implied alpha sits in [0.4, 0.6]
  pick%   fraction with alpha < 0.2 or > 0.8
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
ap.add_argument('--models',
                default='save/run_tc_v1/epoch_20.pth:configs/train/train-m3svd-fusion.yaml,'
                        'save/run_flow_v1/epoch_8.pth:configs/train/train-m3svd-flow.yaml')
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


def rmse(a, b, msk=None):
    d = (a - b) ** 2
    if msk is None:
        return d.mean().sqrt().item()
    return d[msk.expand_as(d)].mean().sqrt().item()


for spec in args.models.split(','):
    ck, cfgp = spec.split(':')
    try:
        m = load(cfgp, ck)
    except Exception as e:
        print("%s LOAD FAILED: %s" % (ck, str(e)[:80]))
        continue
    print("\n===== %s =====" % Path(ck).parent.name)
    print("%-12s %7s %7s %7s %7s %7s %7s | %7s %7s" % (
        "clip", "e_out", "e_avg", "e_wta", "e_w0", "e_wn", "e_orc", "hedge%", "pick%"))

    acc = []
    for v, L in SEGS:
        f = sorted((VR / v).glob("*.png"))
        ld = lambda p: to_t(Image.open(p).convert("RGB"))
        A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
        IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)

        mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
        ky = torch.ones(1, 1, CH // 8, CW // 8)
        sm = F.conv2d(mo[None], ky)
        idx = sm.flatten().argmax().item()
        cy, cx = divmod(idx, sm.shape[-1])
        y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
        x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
        sl = (slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

        Ac = A[sl].unsqueeze(0).to(dev)
        Bc = B[sl].unsqueeze(0).to(dev)
        Gc = G[sl].unsqueeze(0).to(dev)
        IAc = IA[sl].unsqueeze(0).to(dev)
        IBc = IB[sl].unsqueeze(0).to(dev)

        with torch.inference_mode():
            out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            f01 = m.spynet(Ac, Bc)
            f10 = m.spynet(Bc, Ac)
            W0 = flow_warp(Ac, -0.5 * f01)
            WN = flow_warp(Bc, -0.5 * f10)
            forc = m.spynet(Ac, Gc)              # oracle: uses the GT middle frame
            ORC = flow_warp(Ac, forc)

        # motion mask: top 20% of |A - B| inside the crop
        ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
        thr = torch.quantile(ab.flatten(), 0.80)
        msk = (ab > thr)

        avg = 0.5 * W0 + 0.5 * WN
        d0 = (W0 - Gc) ** 2
        dn = (WN - Gc) ** 2
        wta = torch.where(d0 < dn, W0, WN)       # oracle pick

        e_out = rmse(out, Gc, msk)
        e_avg = rmse(avg, Gc, msk)
        e_wta = rmse(wta, Gc, msk)
        e_w0 = rmse(W0, Gc, msk)
        e_wn = rmse(WN, Gc, msk)
        e_orc = rmse(ORC, Gc, msk)

        # implied per-pixel alpha in  out = a*W0 + (1-a)*WN
        den = (W0 - WN)
        sel = den.abs().mean(dim=1, keepdim=True) > 0.03
        a_px = ((out - WN) * den).sum(dim=1, keepdim=True) / (den * den).sum(dim=1, keepdim=True).clamp(min=1e-6)
        selm = (sel & msk)
        if selm.sum() > 0:
            av = a_px[selm]
            hedge = ((av > 0.4) & (av < 0.6)).float().mean().item() * 100
            pick = ((av < 0.2) | (av > 0.8)).float().mean().item() * 100
        else:
            hedge = pick = float('nan')

        print("%-12s %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f | %7.1f %7.1f" % (
            v, e_out, e_avg, e_wta, e_w0, e_wn, e_orc, hedge, pick))
        acc.append((e_out, e_avg, e_wta, e_w0, e_wn, e_orc, hedge, pick))

    r = np.array(acc).mean(axis=0)
    print("%-12s %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f | %7.1f %7.1f  <== MEAN" % tuple(["MEAN"] + list(r)))
    del m
    torch.cuda.empty_cache()
