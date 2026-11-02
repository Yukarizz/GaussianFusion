"""Re-test the flow-warp injection on the new run_flow_v1 checkpoint.

out = (1-m) * render + m * warp_ref,  warp_ref = 0.5*(warp(V0,-t*F01)+warp(VN,-(1-t)*F10))

Reports ->GT, ->tgt, motion-region error and ghost% for each m, on the same
fixed large-motion segments (and the 5-segment mean), so we can see whether the
geometric gain still holds on the L_flow checkpoint and what it costs.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
from warp_utils import flow_warp
import models

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_flow_v1/epoch_8.pth')
ap.add_argument('--config', default='configs/train/train-m3svd-flow.yaml')
ap.add_argument('--gpu', default='1')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")

cfg = yaml.safe_load(open(args.config))
m = models.make(cfg["model"]).to(dev)
d = torch.load(args.ckpt, map_location="cpu")
sd = d["model"] if isinstance(d, dict) and "model" in d else d
sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False)
m.eval()


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


MS = [0.0, 0.15, 0.25, 0.40, 0.60, 1.00]
R = {k: {"gt": [], "tgt": [], "err": [], "ghost": []} for k in MS}
tau = torch.tensor([0.5], device=dev)

print("%-12s %-5s %8s %8s %8s %7s" % ("video", "m", "->GT", "->tgt", "mot_err", "ghost%"))
print("-" * 54)
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name)
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        f01, f10 = m.spynet(a, b), m.spynet(b, a)
        w = (0.5 * flow_warp(a, -0.5 * f01) + 0.5 * flow_warp(b, -0.5 * f10)).clamp(0, 1)
        tg = ftgt(g, ld(IR / v / f[L + 4].name))
        blend = (0.5 * a + 0.5 * b).clamp(0, 1)
        dd = (g - blend).abs().mean(dim=1, keepdim=True)
        mk = dd > torch.quantile(dd.flatten(), 0.95)
        for mm in MS:
            out = ((1 - mm) * o + mm * w).clamp(0, 1)
            eg = (out - g).abs().mean(dim=1, keepdim=True)
            eb = (out - blend).abs().mean(dim=1, keepdim=True)
            R[mm]["gt"].append(psnr(out, g))
            R[mm]["tgt"].append(psnr(out, tg))
            R[mm]["err"].append(eg[mk].mean().item())
            R[mm]["ghost"].append((eb < eg)[mk].float().mean().item() * 100)
        print("%-12s %-5.2f %8.3f %8.3f %8.4f %6.1f%%" % (
            v, 0.0, R[0.0]["gt"][-1], R[0.0]["tgt"][-1], R[0.0]["err"][-1], R[0.0]["ghost"][-1]))

print("-" * 54)
print("%-12s %-5s %8s %8s %8s %7s" % ("MEAN", "m", "->GT", "->tgt", "mot_err", "ghost%"))
for mm in MS:
    print("%-12s %-5.2f %8.3f %8.3f %8.4f %6.1f%%" % (
        "", mm, np.mean(R[mm]["gt"]), np.mean(R[mm]["tgt"]),
        np.mean(R[mm]["err"]), np.mean(R[mm]["ghost"])))
