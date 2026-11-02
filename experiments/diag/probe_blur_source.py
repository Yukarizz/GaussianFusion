"""Is the blur motion-specific, or does the renderer blur everything?

Compares gradient energy (a blunt but honest sharpness measure) of the output
against the target, separately in motion regions and in static regions, and
puts the two obvious baselines next to it:

    warp_ref = 0.5*(warp(V0,-t*F01) + warp(VN,-(1-t)*F10))
    blend    = 0.5*(V0 + VN)

If warp_ref is as sharp as the target but the model is not, the model is adding
blur on top of the warp. If both are equally soft in STATIC regions too, the
Gaussian splat itself (half-res ps-grid colour + radius 3-5 averaging) is the
limiter and no motion work will sharpen anything.
"""
import sys, torch, yaml, numpy as np, kornia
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


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()
    return 0.5 * (gy[..., :-1] + gx[..., :-1, :])     # [B,3,H-1,W-1]


def sharp_ratio(out, ref, mask):
    """mean gradient energy of out / ref inside mask (resized to grad map)."""
    m = mask[:, :, :-1, :-1].expand_as(gmap(out))
    a = gmap(out)[m].mean().item()
    b = gmap(ref)[m].mean().item()
    return a / max(b, 1e-8)


cfg = yaml.safe_load(open("configs/train/train-m3svd-flow.yaml"))
m = models.make(cfg["model"]).to(dev)
d = torch.load("save/run_flow_v1/epoch_8.pth", map_location="cpu")
sd = d["model"] if isinstance(d, dict) and "model" in d else d
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

tau = torch.tensor([0.5], device=dev)
print("%-11s %-10s %9s %9s" % ("video", "region", "model/T", "warp/T"))
print("-" * 44)
acc = {"motion": [], "static": []}
accw = {"motion": [], "static": []}
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mot = dd > torch.quantile(dd.flatten(), 0.95)
    sta = dd < torch.quantile(dd.flatten(), 0.50)
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        f01, f10 = m.spynet(a, b), m.spynet(b, a)
        w = (0.5 * flow_warp(a, -0.5 * f01) + 0.5 * flow_warp(b, -0.5 * f10)).clamp(0, 1)
    for name, mk in (("motion", mot), ("static", sta)):
        r_o = sharp_ratio(o, T, mk)
        r_w = sharp_ratio(w, T, mk)
        acc[name].append(r_o)
        accw[name].append(r_w)
        print("%-11s %-10s %9.3f %9.3f" % (v, name, r_o, r_w))
print("-" * 44)
for name in ("motion", "static"):
    print("%-11s %-10s %9.3f %9.3f" % ("MEAN", name, np.mean(acc[name]), np.mean(accw[name])))
