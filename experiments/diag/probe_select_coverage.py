"""How much of the ghosting is SELECTABLE, and how much needs SYNTHESIS?

Every selection-style fix (lambda_sel, FB consistency) assumes: for a ghosted
pixel, one of the two warped endpoints is (nearly) correct, so the job is to
pick the right one. That assumption has never been measured.

For motion pixels we report the distribution of
    best = min(|c0 - T|, |c1 - T|)
i.e. how close the BETTER endpoint gets to the target. Then:

  coverage(tau) = P(best <= tau)          -> fraction that selection can fix
  e_gated(tau)  = pick where best<=tau, average elsewhere

If coverage stays low even at generous tau, the problem is that the true middle
frame lies BETWEEN both warps (occlusion / non-linear motion) and no selection
rule -- learned or not -- can reach it; only synthesis can.

Run: python experiments/diag/probe_select_coverage.py [--gpu 1]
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
TAUS = [0.04, 0.06, 0.08, 0.12, 0.16, 0.20, 0.30]


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg["model"]).to(dev)
    d = torch.load(ckpt, map_location="cpu")
    sd = d["model"] if isinstance(d, dict) and "model" in d else d
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


m = load(args.config, args.model)
tau_t = torch.tensor([0.5], device=dev)

cov = {t: [] for t in TAUS}
e_avg_l, e_wta_l, e_out_l = [], [], []
e_gated = {t: [] for t in TAUS}
d_both_wrong_out, d_both_wrong_avg = [], []
frac_bothwrong = []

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

    e0 = (c0 - Ty).abs()
    e1 = (c1 - Ty).abs()
    best = torch.minimum(e0, e1)
    pick = torch.where(e0 <= e1, c0, c1)
    avg = 0.5 * (c0 + c1)

    bm = best[msk]
    for t in TAUS:
        cov[t].append((bm <= t).float().mean().item())
        g = torch.where(best <= t, pick, avg)
        e_gated[t].append(((g - Ty).abs()[msk].mean()).item())

    e_avg_l.append((avg - Ty).abs()[msk].mean().item())
    e_wta_l.append((pick - Ty).abs()[msk].mean().item())
    e_out_l.append((oy - Ty).abs()[msk].mean().item())

    bw = (best > 0.15) & msk
    frac_bothwrong.append(bw.float().sum().item() / max(msk.float().sum().item(), 1))
    if bw.sum() > 0:
        d_both_wrong_out.append(((oy - Ty).abs()[bw].mean().item()))
        d_both_wrong_avg.append(((avg - Ty).abs()[bw].mean().item()))

    print("%-12s cov@0.08=%5.1f%%  cov@0.16=%5.1f%%  bothwrong=%5.1f%%  e_avg=%.4f e_wta=%.4f e_out=%.4f"
          % (v, cov[0.08][-1] * 100, cov[0.16][-1] * 100, frac_bothwrong[-1] * 100,
             e_avg_l[-1], e_wta_l[-1], e_out_l[-1]))

print("\n===== top-20%% motion pixels, %d clips =====" % len(SEGS))
print("  %-6s %10s %10s %10s" % ("tau", "coverage", "e_gated", "gain vs avg"))
base = float(np.mean(e_avg_l))
for t in TAUS:
    c = float(np.mean(cov[t])); g = float(np.mean(e_gated[t]))
    print("  %-6.2f %9.1f%% %10.4f %+10.4f" % (t, c * 100, g, g - base))
print("\n  e_avg (always average) = %.4f" % base)
print("  e_wta (always pick)    = %.4f" % float(np.mean(e_wta_l)))
print("  e_out (model)          = %.4f" % float(np.mean(e_out_l)))
print("  both-warp-wrong (>0.15) share = %.1f%% of motion pixels"
      % (float(np.mean(frac_bothwrong)) * 100))
if d_both_wrong_out:
    print("  on those pixels: model %.4f vs average %.4f"
          % (float(np.mean(d_both_wrong_out)), float(np.mean(d_both_wrong_avg))))
