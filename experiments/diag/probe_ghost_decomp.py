"""Decompose the ghosting error into three competing explanations.

For a motion ROI we ask which simple model best explains the network output:

  (1) double exposure   out ~ a*A + (1-a)*B        A=V0, B=VN   (a ~ 0.5 => hedge)
  (1b) warped hedge     out ~ a*W0 + (1-a)*WN      W = flow-warped endpoints
  (2) renderer blur     out ~ blur_sigma(GT)       sigma in px
  (3) misalignment      out ~ GT shifted by d      d in px

Whichever hypothesis has the lowest residual is the thing to attack.
"""
import sys, argparse, torch, yaml, numpy as np
sys.path.insert(0, ".")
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
ap.add_argument('--crop', default='320,240')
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


def gblur(x, s):
    """Gaussian blur with std s (px), separable, zero pad."""
    if s <= 1e-3:
        return x
    r = int(3 * s + 1)
    xs = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (xs / s) ** 2)
    k = k / k.sum()
    kx = k.view(1, 1, 1, -1).expand(3, 1, 1, -1).contiguous()
    ky = k.view(1, 1, -1, 1).expand(3, 1, -1, 1).contiguous()
    x = torch.nn.functional.conv2d(x, kx, padding=(0, r), groups=3)
    x = torch.nn.functional.conv2d(x, ky, padding=(r, 0), groups=3)
    return x


def fit_alpha(out, A, B):
    """least squares a in  out ~ a*A + (1-a)*B"""
    d = A - B
    r = out - B
    a = (r * d).sum() / (d * d).sum().clamp(min=1e-8)
    return a.item()


def shift(x, dy, dx):
    return torch.roll(x, shifts=(dy, dx), dims=(-2, -1))


tau = torch.tensor([0.5], device=dev)

for spec in args.models.split(','):
    ck, cfgp = spec.split(':')
    try:
        m = load(cfgp, ck)
    except Exception as e:
        print("%s LOAD FAILED: %s" % (ck, str(e)[:80]))
        continue
    print("\n===== %s =====" % Path(ck).parent.name)
    print("%-12s %7s %7s %7s | %7s %7s %7s | %7s %7s" % (
        "clip", "err_gt", "a_hedge", "err_hedge", "a_warp", "err_warp",
        "sigma", "err_blur", "err_shift"))

    acc = []
    for v, L in SEGS:
        f = sorted((VR / v).glob("*.png"))
        ld = lambda p: to_t(Image.open(p).convert("RGB"))
        A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
        IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name)

        # ---- pick the ROI with the most motion (CPU, full frame) ----
        mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
        ky = torch.ones(1, 1, CH // 8, CW // 8)
        sm = torch.nn.functional.conv2d(mo[None], ky)
        idx = sm.flatten().argmax().item()
        w = sm.shape[-1]
        cy, cx = divmod(idx, w)
        y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
        x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
        y1, x1 = y0 + CH, x0 + CW

        Ac = A[:, y0:y1, x0:x1].unsqueeze(0).to(dev)
        Bc = B[:, y0:y1, x0:x1].unsqueeze(0).to(dev)
        Gc = G[:, y0:y1, x0:x1].unsqueeze(0).to(dev)
        IAc = IA[:, y0:y1, x0:x1].unsqueeze(0).to(dev)
        IBc = IB[:, y0:y1, x0:x1].unsqueeze(0).to(dev)

        with torch.inference_mode():
            out = m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
            f01 = m.spynet(Ac, Bc)   # 0 -> N
            f10 = m.spynet(Bc, Ac)   # N -> 0
            W0 = flow_warp(Ac, -0.5 * f01)
            WN = flow_warp(Bc, -0.5 * f10)

        rmse = lambda x: (((out - x) ** 2).mean().sqrt()).item()
        e_gt = rmse(Gc)

        # (1) plain double exposure of the two endpoints
        a1 = fit_alpha(out, Ac, Bc)
        e_h = rmse(a1 * Ac + (1 - a1) * Bc)
        # (1b) double exposure of the flow-warped endpoints
        a2 = fit_alpha(out, W0, WN)
        e_w = rmse(a2 * W0 + (1 - a2) * WN)
        # (2) blur of GT
        best = (1e9, 0.0)
        for s in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            e = rmse(gblur(Gc, s))
            if e < best[0]:
                best = (e, s)
        e_b, sg = best
        # (3) misalignment: best integer shift of GT
        bests = (1e9, 0, 0)
        for dy in range(-6, 7):
            for dx in range(-6, 7):
                e = rmse(shift(Gc, dy, dx))
                if e < bests[0]:
                    bests = (e, dy, dx)
        e_s = bests[0]

        print("%-12s %7.4f %7.3f %7.4f | %7.3f %7.4f %7.4f | %7.4f %7.4f" % (
            v, e_gt, a1, e_h, a2, e_w, sg, e_b, e_s))
        acc.append((e_gt, a1, e_h, a2, e_w, sg, e_b, e_s))

    r = np.array(acc).mean(axis=0)
    print("%-12s %7.4f %7.3f %7.4f | %7.3f %7.4f %7.4f | %7.4f %7.4f  <== MEAN" % tuple(["MEAN"] + list(r)))
    del m
    torch.cuda.empty_cache()
