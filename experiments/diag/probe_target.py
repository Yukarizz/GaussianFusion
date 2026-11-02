"""Is the ghosting already baked into the training target?

The model is trained mainly against the fusion target T = max(Y_vis, Y_ir)
(-->tgt 27.5 dB) and only secondarily against the visible ground truth
(-->gt 20.7 dB; a plain blend scores 33.8 dB on it). So "the car looks like a
translucent double image in the visible view" may not be a model failure at
all -- it may be the target's own appearance.

Measures, inside the motion mask of five large-motion clips:
  * is T closer to the naive blend (double exposure) than to vis_gt?
  * how far apart are the visible and infrared views of the same instant?
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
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


tau = torch.tensor([0.5], device=dev)
rows = []
print("%-11s %7s %7s %7s %7s %7s %7s" %
      ("video", "T~visGT", "T~blend", "ir~vis", "mdl~GT", "mdl~T", "blend~GT"))
print("-" * 62)
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name)
    ig = ld(IR / v / f[L + 4].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    T = ftgt(g, ig)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mk = dd > torch.quantile(dd.flatten(), 0.95)
    e = lambda x, y: (x - y).abs().mean(dim=1, keepdim=True)[mk].mean().item()
    with torch.inference_mode():
        o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        # apparent displacement between the two modalities at the SAME instant
        fi = m.spynet(g, ig)
        shift = fi.norm(dim=1).mean().item()
    r = dict(v=v,
             T_gt=e(T, g), T_blend=e(T, blend), ir_vis=e(ig, g),
             mdl_gt=e(o, g), mdl_T=e(o, T), blend_gt=e(blend, g), shift=shift)
    rows.append(r)
    print("%-11s %7.4f %7.4f %7.4f %7.4f %7.4f %7.4f" %
          (v, r["T_gt"], r["T_blend"], r["ir_vis"], r["mdl_gt"], r["mdl_T"], r["blend_gt"]))

print("-" * 62)
km = ["T_gt", "T_blend", "ir_vis", "mdl_gt", "mdl_T", "blend_gt"]
print("%-11s" % "MEAN" + "".join("%7.4f " % np.mean([r[k] for r in rows]) for k in km))
print("\nmean |flow(vis_gt -> ir_gt)| at the same instant: %.2f px"
      % np.mean([r["shift"] for r in rows]))
print("\nverdict: target closer to blend than to vis_gt?  %s"
      % ("YES - the target itself is double-exposed" if np.mean([r["T_blend"] for r in rows])
         < np.mean([r["T_gt"] for r in rows]) else "no - target tracks the visible GT"))
