"""How sharp can the renderer get if we hand it perfect colours?

Feeds the target's own colours (average-pooled onto the Gaussian grid) into the
splatter, keeping the model's own covariances and offsets, then measures how
much of the target's gradient energy survives and how big the residual error is.

    ceiling sharpness ~= 1.0  -> the splat is not the limiter; the blur comes
                                from the learned colours / the training loss
    ceiling sharpness ~= 0.7  -> the renderer itself caps sharpness; more
                                Gaussians or a full-res refinement is required
"""
import sys, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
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
print("%-11s %-12s %10s %10s %8s" % ("video", "render", "sharp_mot", "sharp_sta", "->tgt"))
print("-" * 56)
A = {"model": [], "ceiling": []}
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
        ps_h, ps_w = a.shape[2] // 2, a.shape[3] // 2
        # the target's own colour, on the Gaussian grid
        col = torch.nn.functional.adaptive_avg_pool2d(T, (ps_h, ps_w))
        m._color_override = col.permute(0, 2, 3, 1).reshape(1, ps_h * ps_w, 3).contiguous()
        oc = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        m._color_override = None
    A["model"].append((sharp_ratio(o, T, mot), sharp_ratio(o, T, sta), psnr(o, T)))
    A["ceiling"].append((sharp_ratio(oc, T, mot), sharp_ratio(oc, T, sta), psnr(oc, T)))
    print("%-11s %-12s %10.3f %10.3f %8.3f" % (v, "model", *A["model"][-1]))
    print("%-11s %-12s %10.3f %10.3f %8.3f" % (v, "PERFECT col", *A["ceiling"][-1]))
print("-" * 56)
for k in ("model", "ceiling"):
    arr = np.array(A[k]).mean(axis=0)
    print("%-11s %-12s %10.3f %10.3f %8.3f" % ("MEAN", k, *arr))
