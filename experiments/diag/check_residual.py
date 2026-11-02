"""Did L_flow actually teach the residual head something?

Loads run_tc_v1 (before) and run_flow_v1 (after) and, on the same fixed
large-motion segments, compares the endpoint->middle warp error with and
without the predicted residual:

    err_base = |warp(V0, -tau*F01)                 - GT|
    err_res  = |warp(V0, -(tau*F01 + res_0))       - GT|

If L_flow worked, err_res should drop below err_base by a real margin, and
(predicted) res magnitude should be non-zero.
"""
import sys, torch, yaml
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
from warp_utils import flow_warp
import models

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225),
        ("0114_1551", 381), ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg["model"]).to(dev)
    d = torch.load(ckpt, map_location="cpu")
    sd = d["model"] if isinstance(d, dict) and "model" in d else d
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


samples = []
for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    s = dict(v=v, L=L, v0=ld(f[L]), vN=ld(f[L + 8]), gt=ld(f[L + 4]))
    s["i0"] = ld(IR / v / f[L].name)
    s["iN"] = ld(IR / v / f[L + 8].name)
    samples.append(s)

tau = torch.tensor([0.5], device=dev)

print("%-12s %-10s %8s %8s %8s %7s" % ("video", "ckpt", "err_base", "err_res", "delta", "|res|px"))
print("-" * 58)
summary = {}
for tag, ckpt in [("tc_v1", "save/run_tc_v1/epoch_20.pth"),
                  ("flow_v1", "save/run_flow_v1/epoch_8.pth")]:
    cfg = ("configs/train/train-m3svd-fusion.yaml" if tag == "tc_v1"
           else "configs/train/train-m3svd-flow.yaml")
    m = load(cfg, ckpt)
    rows = []
    for s in samples:
        with torch.inference_mode():
            m.arm_flow_selfsup()
            m(s["v0"], s["i0"], s["vN"], s["iN"], scale=(1.0, 1.0), tau=tau)
            f01, f10, res, v0, vN, _ = m._flow_cache
            m.compute_flow_selfsup(s["gt"])   # fills _temporal_stats
            st = m._temporal_stats
            eb, er = st["flow_err_base"], st["flow_err_res"]
        rows.append((eb, er, (st.get("flow_res_abs_mean") or 0.0)))
        print("%-12s %-10s %8.4f %8.4f %+8.4f %7.2f" % (s["v"], tag, eb, er, er - eb, rows[-1][2]))
    n = len(rows)
    a = (sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n, sum(r[2] for r in rows) / n)
    summary[tag] = a
    print("%-12s %-10s %8.4f %8.4f %+8.4f %7.2f" % ("MEAN", tag, a[0], a[1], a[1] - a[0], a[2]))
    print("-" * 58)
    del m
    torch.cuda.empty_cache()

b, a = summary["tc_v1"], summary["flow_v1"]
print("\nbefore: base %.4f  with_res %.4f  (residual buys %+.4f)" % (b[0], b[1], b[1] - b[0]))
print("after : base %.4f  with_res %.4f  (residual buys %+.4f)" % (a[0], a[1], a[1] - a[0]))
