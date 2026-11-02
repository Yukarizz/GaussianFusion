"""Is infrared flow better than visible flow for moving objects?

M3SVD is visible + infrared. Thermal images have clean, high-contrast object
silhouettes and no textureless-paint / shadow confusions, so the flow estimated
on IR may well track a moving car better than the flow estimated on visible.
If so, warping the visible content with the IR flow (or with the better of the
two per pixel) is a free improvement at inference.

Compares endpoint->middle warp error against the visible ground truth for
visible flow, infrared flow, their average, and a per-pixel winner-takes-all
chosen by forward-backward consistency.
"""
import sys, torch, yaml, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
from warp_utils import flow_warp
import models

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")

cfg = yaml.safe_load(open("configs/train/train-m3svd-flow.yaml"))
m = models.make(cfg["model"]).to(dev)
d = torch.load("save/run_flow_v1/epoch_8.pth", map_location="cpu")
sd = d["model"] if isinstance(d, dict) and "model" in d else d
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

print("%-11s %9s %9s %9s %9s %9s %9s" %
      ("video", "vis_flow", "ir_flow", "avg", "wta", "fb_vis", "fb_ir"))
print("-" * 70)
acc = {k: [] for k in ("vis", "ir", "avg", "wta", "fbv", "fbi")}
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mk = dd > torch.quantile(dd.flatten(), 0.95)
    with torch.inference_mode():
        fv01, fv10 = m.spynet(a, b), m.spynet(b, a)
        fi01, fi10 = m.spynet(ia, ib), m.spynet(ib, ia)
        w_vis = flow_warp(a, -0.5 * fv01)
        w_ir = flow_warp(a, -0.5 * fi01)
        w_avg = 0.5 * (w_vis + w_ir)
        # forward-backward error of each modality
        fbv = (fv01 + flow_warp(fv10, -0.5 * fv01)).norm(dim=1, keepdim=True)
        fbi = (fi01 + flow_warp(fi10, -0.5 * fi01)).norm(dim=1, keepdim=True)
        wta = torch.where((fbi < fbv).expand_as(a), w_ir, w_vis)
    e = lambda t: (t - g).abs().mean(dim=1, keepdim=True)[mk].mean().item()
    r = (e(w_vis), e(w_ir), e(w_avg), e(wta),
         fbv[mk].mean().item(), fbi[mk].mean().item())
    for k, val in zip(("vis", "ir", "avg", "wta", "fbv", "fbi"), r):
        acc[k].append(val)
    print("%-11s %9.4f %9.4f %9.4f %9.4f %9.2f %9.2f" % (v, *r))
print("-" * 70)
print("%-11s %9.4f %9.4f %9.4f %9.4f %9.2f %9.2f" %
      ("MEAN", *[np.mean(acc[k]) for k in ("vis", "ir", "avg", "wta", "fbv", "fbi")]))
best = min(("vis", "ir", "avg", "wta"), key=lambda k: np.mean(acc[k]))
print("\nbest warp source: %s (%.4f) vs visible-only %.4f" %
      (best, np.mean(acc[best]), np.mean(acc["vis"])))
