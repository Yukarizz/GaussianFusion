"""How good is a plain motion-compensated warp, used directly as the output?

The hedge probe showed (5 motion crops, top-20% motion pixels):
    e_out 0.1988  >  e_avg 0.1648  >  e_wta 0.1264
i.e. the trained model is WORSE than 0.5*warp(V0) + 0.5*warp(VN).

This probe scores the candidate output constructions end to end so we know
whether "out = warp-average + learned residual" is worth building:

    model    what the network currently outputs
    avgvis   0.5*warp(V0) + 0.5*warp(VN)                (visible only)
    warpT    max-Y fusion of the two warped modalities  (same rule as target)
    blend    0.5*V0 + 0.5*VN, the naive double exposure (ghost reference)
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


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)


def psnr(a, b, msk=None):
    d = (a - b) ** 2
    if msk is not None:
        d = d[msk.expand_as(d)]
    return (-10 * torch.log10(d.mean().clamp(min=1e-12))).item()


tau = torch.tensor([0.5], device=dev)

for spec in args.models.split(','):
    ck, cfgp = spec.split(':')
    try:
        m = load(cfgp, ck)
    except Exception as e:
        print("%s LOAD FAILED: %s" % (ck, str(e)[:80]))
        continue
    print("\n===== %s =====" % Path(ck).parent.name)
    print("%-12s | %-19s | %-19s | %-19s" % ("clip", "model", "avgvis", "warpT"))
    print("%-12s | %6s %6s %5s | %6s %6s %5s | %6s %6s %5s" % (
        "", "->GT", "->tgt", "gh%", "->GT", "->tgt", "gh%", "->GT", "->tgt", "gh%"))

    acc = []
    for v, L in SEGS:
        f = sorted((VR / v).glob("*.png"))
        ld = lambda p: to_t(Image.open(p).convert("RGB"))
        A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
        IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name); IG = ld(IR / v / f[L + 4].name)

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
        IGc = IG[sl].unsqueeze(0).to(dev)

        with torch.inference_mode():
            out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            f01 = m.spynet(Ac, Bc)
            f10 = m.spynet(Bc, Ac)
            W0v = flow_warp(Ac, -0.5 * f01); WNv = flow_warp(Bc, -0.5 * f10)
            W0i = flow_warp(IAc, -0.5 * f01); WNi = flow_warp(IBc, -0.5 * f10)

        avgvis = (0.5 * W0v + 0.5 * WNv).clamp(0, 1)
        avgir = (0.5 * W0i + 0.5 * WNi).clamp(0, 1)
        warpT = ftgt(avgvis, avgir)
        blend = (0.5 * Ac + 0.5 * Bc).clamp(0, 1)
        T = ftgt(Gc, IGc)

        ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
        msk = ab > torch.quantile(ab.flatten(), 0.80)

        def row(x):
            p_gt = psnr(x, Gc, msk)
            p_tg = psnr(x, T, msk)
            eg = (x - Gc).abs().mean(dim=1, keepdim=True)
            eb = (x - blend).abs().mean(dim=1, keepdim=True)
            gh = (eb < eg)[msk].float().mean().item() * 100
            return p_gt, p_tg, gh

        r1, r2, r3 = row(out), row(avgvis), row(warpT)
        print("%-12s | %6.2f %6.2f %5.1f | %6.2f %6.2f %5.1f | %6.2f %6.2f %5.1f" % (
            v, *r1, *r2, *r3))
        acc.append(list(r1) + list(r2) + list(r3))

    r = np.array(acc).mean(axis=0)
    print("%-12s | %6.2f %6.2f %5.1f | %6.2f %6.2f %5.1f | %6.2f %6.2f %5.1f  <== MEAN" % tuple(["MEAN"] + list(r)))
    del m
    torch.cuda.empty_cache()
