"""Can forward-backward flow consistency pick the right endpoint for free?

The base image is maxY(avg(warp(V0), warp(VN))) -- a 50/50 double exposure
wherever the two warps disagree. The oracle per-pixel pick is 23% better than
that average, so the question is whether any *cheap, training-free* signal
approximates the oracle.

Forward-backward consistency is the natural candidate: where f01 and f10
disagree, the warp coming through that flow is the untrustworthy one (usually
occlusion or a flow failure on a moving car). This probe compares, on the top
20% motion pixels, all in the target's own luma space:

  e_avg    average of the two fused candidates        (what the base does now)
  e_hard   per-pixel pick by lower FB error
  e_soft   softmax blend by FB error
  e_wta    oracle per-pixel pick against the target   (upper bound)
"""
import sys, argparse, torch, numpy as np
sys.path.insert(0, ".")
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--gpu', default='2')
ap.add_argument('--crop', default='288,224')
ap.add_argument('--tau', type=float, default=0.5)
args = ap.parse_args()
import os
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
dev = "cuda"

to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CH, CW = [int(x) for x in args.crop.split(',')]
tau_v = args.tau


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def rmse(a, b, msk):
    d = (a - b) ** 2
    return d[msk.expand_as(d)].mean().sqrt().item()


def load_flow_net():
    import yaml
    cfg = yaml.safe_load(open('configs/train/train-m3svd-res.yaml'))
    m = models.make(cfg["model"]).cuda()
    d = torch.load('save/run_res_v1/epoch_6.pth', map_location="cpu")
    sd = d["model"] if isinstance(d, dict) and "model" in d else d
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


m = load_flow_net()
print("tau=%.2f  crop=%dx%d  (frozen flow net from run_res_v1)" % (tau_v, CW, CH))
print("%-12s %7s %7s %7s %7s %7s | %s" % (
    "clip", "e_avg", "e_hard", "e_soft", "e_wta", "e_fb0", "fb-pick agree%"))

acc = []
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    step = 8
    lt = int(round(step * tau_v))
    ld = lambda p: to_t(Image.open(p).convert("RGB"))
    A = ld(f[L]); B = ld(f[L + step]); G = ld(f[L + lt])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + step].name)
    IG = ld(IR / v / f[L + lt].name)

    mo = (G - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
    ky = torch.ones(1, 1, CH // 8, CW // 8)
    sm = F.conv2d(mo[None], ky)
    idx = sm.flatten().argmax().item()
    cy, cx = divmod(idx, sm.shape[-1])
    y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
    x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))
    sl = (slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

    Ac = A[sl].unsqueeze(0).cuda(); Bc = B[sl].unsqueeze(0).cuda()
    Gc = G[sl].unsqueeze(0).cuda()
    IAc = IA[sl].unsqueeze(0).cuda(); IBc = IB[sl].unsqueeze(0).cuda()
    IGc = IG[sl].unsqueeze(0).cuda()

    with torch.inference_mode():
        f01 = m.spynet(Ac, Bc)
        f10 = m.spynet(Bc, Ac)
        W0 = flow_warp(Ac, -tau_v * f01)
        WN = flow_warp(Bc, -(1.0 - tau_v) * f10)
        I0 = flow_warp(IAc, -tau_v * f01)
        IN = flow_warp(IBc, -(1.0 - tau_v) * f10)

        # forward-backward consistency, evaluated on each source grid
        e01 = (f01 + flow_warp(f10, f01)).abs().mean(dim=1, keepdim=True)
        e10 = (f10 + flow_warp(f01, f10)).abs().mean(dim=1, keepdim=True)
        # align the error maps to tau with the same warp the image got
        c0m = flow_warp(e01, -tau_v * f01)
        c1m = flow_warp(e10, -(1.0 - tau_v) * f10)

    c0 = torch.max(luma(W0), I0[:, 0:1])
    c1 = torch.max(luma(WN), IN[:, 0:1])
    Ty = torch.max(luma(Gc), IGc[:, 0:1])
    avg = 0.5 * (c0 + c1)

    hard = torch.where(c0m < c1m, c0, c1)
    T = 0.5
    w0 = torch.exp(-c0m / T); w1 = torch.exp(-c1m / T)
    soft = (w0 * c0 + w1 * c1) / (w0 + w1).clamp(min=1e-6)
    orc = torch.where(((c0 - Ty).abs() < (c1 - Ty).abs()), c0, c1)

    ab = (Ac - Bc).abs().mean(dim=1, keepdim=True)
    msk = (ab > torch.quantile(ab.flatten(), 0.80))

    e_avg = rmse(avg, Ty, msk)
    e_hard = rmse(hard, Ty, msk)
    e_soft = rmse(soft, Ty, msk)
    e_wta = rmse(orc, Ty, msk)
    e_fb0 = rmse(c0, Ty, msk)
    agree = ((c0m < c1m) == ((c0 - Ty).abs() < (c1 - Ty).abs())).float()
    agree = agree[msk.expand_as(agree)].mean().item() * 100

    print("%-12s %7.4f %7.4f %7.4f %7.4f %7.4f | %5.1f" % (
        v, e_avg, e_hard, e_soft, e_wta, e_fb0, agree))
    acc.append([e_avg, e_hard, e_soft, e_wta, e_fb0, agree])

r = np.array(acc).mean(axis=0)
print("%-12s %7.4f %7.4f %7.4f %7.4f %7.4f | %5.1f  <== MEAN" % tuple(["MEAN"] + list(r)))
print("\nhard vs avg: %+.2f%%   soft vs avg: %+.2f%%   oracle vs avg: %+.2f%%"
      % ((r[1] / r[0] - 1) * 100, (r[2] / r[0] - 1) * 100, (r[3] / r[0] - 1) * 100))
