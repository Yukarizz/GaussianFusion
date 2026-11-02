"""Does injecting the warp actually de-blur, or just move pixels around?

ghost% barely moved with the warp injection, but ghost% is a binary per-pixel
vote and can be insensitive. Gradient energy is a better proxy for "does this
look smeared". Sweeps the injection weight and reports sharpness in motion and
static regions alongside ->GT / ->tgt.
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
    return 0.5 * (gy[..., :-1] + gx[..., :-1, :])


def sharp_ratio(out, ref, mask):
    m = mask[:, :, :-1, :-1].expand_as(gmap(out))
    return gmap(out)[m].mean().item() / max(gmap(ref)[m].mean().item(), 1e-8)


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


cfg = yaml.safe_load(open("configs/train/train-m3svd-flow.yaml"))
m = models.make(cfg["model"]).to(dev)
d = torch.load("save/run_flow_v1/epoch_8.pth", map_location="cpu")
sd = d["model"] if isinstance(d, dict) and "model" in d else d
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()

tau = torch.tensor([0.5], device=dev)
MS = [0.0, 0.25, 0.40, 0.60]
acc = {k: {"gt": [], "tgt": [], "sm": [], "ss": [], "gh": []} for k in MS}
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
    for mm in MS:
        out = ((1 - mm) * o + mm * w).clamp(0, 1)
        eg = (out - g).abs().mean(dim=1, keepdim=True)
        eb = (out - blend).abs().mean(dim=1, keepdim=True)
        acc[mm]["gt"].append(psnr(out, g))
        acc[mm]["tgt"].append(psnr(out, T))
        acc[mm]["sm"].append(sharp_ratio(out, T, mot))
        acc[mm]["ss"].append(sharp_ratio(out, T, sta))
        acc[mm]["gh"].append((eb < eg)[mot].float().mean().item() * 100)

print("%-6s %8s %8s %10s %10s %8s" % ("m", "->GT", "->tgt", "sharp_mot", "sharp_sta", "ghost%"))
print("-" * 56)
for mm in MS:
    print("%-6.2f %8.3f %8.3f %10.3f %10.3f %7.1f%%" % (
        mm, np.mean(acc[mm]["gt"]), np.mean(acc[mm]["tgt"]),
        np.mean(acc[mm]["sm"]), np.mean(acc[mm]["ss"]), np.mean(acc[mm]["gh"])))
