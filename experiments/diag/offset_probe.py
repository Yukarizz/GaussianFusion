"""Is the learned offset head the reason moving objects smear?

Gaussian centres are placed by `offset_tau` alone (flow_driven_xyz is off).
If that head under-moves -- the classic L1 "hedge your bets" solution -- each
Gaussian sits between where the object is at t=0 and where it is at t=N, and
the renderer averages them into a semi-transparent double image.

Test: shove the true displacement (tau * flow_01, resampled to the Gaussian
grid) into the offset slot and see whether ->GT / ghost% jump. Also compares
the magnitude the head predicts against the magnitude the flow demands.
"""
import sys, argparse, torch, yaml, numpy as np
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


def psnr(a, b):
    return (-10 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


tau = torch.tensor([0.5], device=dev)
SCALES = [0.25, 0.5, 1.0, 2.0]
res = {k: [] for k in ["base"] + SCALES}
gh = {k: [] for k in ["base"] + SCALES}
off_pred, off_need = [], []

print("%-12s %-8s %8s %7s %9s" % ("video", "offset", "->GT", "ghost%", "|off|"))
print("-" * 50)
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name)
    blend = (0.5 * a + 0.5 * b).clamp(0, 1)
    dd = (g - blend).abs().mean(dim=1, keepdim=True)
    mk = dd > torch.quantile(dd.flatten(), 0.95)

    with torch.inference_mode():
        f01 = m.spynet(a, b)
        ps_h, ps_w = a.shape[2] // 2, a.shape[3] // 2
        need = m._flow_to_gaussian_grid(f01 * 0.5, ps_h, ps_w)   # [B, N, 2]

    def run(tag):
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        return psnr(o, g), (eb < eg)[mk].float().mean().item() * 100

    m._offset_override = None
    p0, q0 = run("base")
    st = m._temporal_stats
    op = st.get('offset_abs_mean', float('nan'))
    on = st.get('offset_needed_half', float('nan'))
    off_pred.append(op)
    off_need.append(on)
    res["base"].append(p0)
    gh["base"].append(q0)
    print("%-12s %-8s %8.3f %6.1f%%  pred %.2f / need %.2f" % (v, "learned", p0, q0, op, on))

    for s in SCALES:
        m._offset_override = (s * need)
        p, q = run(s)
        res[s].append(p)
        gh[s].append(q)
        print("%-12s %-8s %8.3f %6.1f%%" % (v, "flow x%.2f" % s, p, q))
    m._offset_override = None
    print("-" * 50)

print("\n%-12s %8s %7s" % ("MEAN", "->GT", "ghost%"))
for k in ["base"] + SCALES:
    nm = "learned" if k == "base" else "flow x%.2f" % k
    print("%-12s %8.3f %6.1f%%" % (nm, np.mean(res[k]), np.mean(gh[k])))
print("\n|offset| predicted %.3f vs flow-demanded %.3f  (ratio %.2f)"
      % (np.mean(off_pred), np.mean(off_need), np.mean(off_pred) / max(np.mean(off_need), 1e-6)))
