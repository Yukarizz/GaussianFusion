"""Separate real ghosting from the visible/infrared modality gap.

Everything so far measured "is the output closer to the naive blend than to the
VISIBLE ground truth". But the model is trained against the fusion target
T = max(Y_vis, Y_ir), which legitimately differs from the visible frame. So a
high ghost% could just mean "the output carries infrared content".

This measures the same question in target space:
    ghost_T% = P( |out - T_blend| < |out - T| )   inside the motion mask
where T_blend is the fusion target built from the endpoint *averages*, i.e. the
double-exposure reference in the target's own space.

If ghost_T% is high, the model really is producing double exposures and the warping
is to blame. If it is low, the apparent ghosting in visible space is mostly the
modality gap, and no amount of motion work will fix it.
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


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg["model"]).to(dev)
    d = torch.load(ckpt, map_location="cpu")
    sd = d["model"] if isinstance(d, dict) and "model" in d else d
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def genergy(x):
    gy = (x[:, :, 1:] - x[:, :, :-1]).abs().mean()
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs().mean()
    return (gy + gx).item()


tau = torch.tensor([0.5], device=dev)
print("%-11s %-9s %8s %8s %8s %8s" %
      ("video", "ckpt", "ghost_vis", "ghost_T", "out~T", "Tsharp"))
print("-" * 58)
agg = {}
for tag, cfgp, ck in [("tc_v1", "configs/train/train-m3svd-fusion.yaml", "save/run_tc_v1/epoch_20.pth"),
                      ("flow_v1", "configs/train/train-m3svd-flow.yaml", "save/run_flow_v1/epoch_8.pth")]:
    m = load(cfgp, ck)
    rows = []
    for v, L in SEGS:
        f = sorted((VR / v).glob("*.png"))
        ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
        a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
        ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
        blend = (0.5 * a + 0.5 * b).clamp(0, 1)
        iblend = (0.5 * ia + 0.5 * ib).clamp(0, 1)
        T = ftgt(g, ig)
        T_blend = ftgt(blend, iblend)
        dd = (g - blend).abs().mean(dim=1, keepdim=True)
        mk = dd > torch.quantile(dd.flatten(), 0.95)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        et = (o - T).abs().mean(dim=1, keepdim=True)
        etb = (o - T_blend).abs().mean(dim=1, keepdim=True)
        gh_vis = (eb < eg)[mk].float().mean().item() * 100
        gh_T = (etb < et)[mk].float().mean().item() * 100
        sharp = genergy(o) / max(genergy(T), 1e-8)
        rows.append((gh_vis, gh_T, et[mk].mean().item(), sharp))
        print("%-11s %-9s %8.1f%% %7.1f%% %8.4f %8.2f" % (v, tag, gh_vis, gh_T, rows[-1][2], sharp))
    agg[tag] = np.array(rows).mean(axis=0)
    print("-" * 58)
    del m
    torch.cuda.empty_cache()

for tag, a in agg.items():
    print("%-9s MEAN  ghost_vis %.1f%%   ghost_T %.1f%%   out~T %.4f   sharpness %.2f"
          % (tag, a[0], a[1], a[2], a[3]))
