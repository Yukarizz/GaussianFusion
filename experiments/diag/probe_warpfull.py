"""Full-frame (640x480) check of the warp-and-fuse baseline vs the trained model.

Inside a motion crop warpT already beat the model (->tgt +1.02 dB), and in
static regions warpT is *identical* to the fusion target by construction.
This measures whether that holds over whole frames, which is the number that
decides whether "out = warpT + zero-init residual" is worth building.
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--models',
                default='save/run_tc_v1/epoch_20.pth:configs/train/train-m3svd-fusion.yaml,'
                        'save/run_flow_v1/epoch_8.pth:configs/train/train-m3svd-flow.yaml')
ap.add_argument('--gpu', default='1')
ap.add_argument('--n', default='4')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
CLIPS = sorted([p.name for p in VR.iterdir() if p.is_dir()])


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg["model"]).to(dev)
    d = torch.load(ckpt, map_location="cpu")
    sd = d["model"] if isinstance(d, dict) and "model" in d else d
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(a, b, msk=None):
    d = (a - b) ** 2
    if msk is not None:
        d = d[msk.expand_as(d)]
    return (-10 * torch.log10(d.mean().clamp(min=1e-12))).item()


tau = torch.tensor([0.5], device=dev)
N = int(args.n)

for spec in args.models.split(','):
    ck, cfgp = spec.split(':')
    try:
        m = load(cfgp, ck)
    except Exception as e:
        print("%s LOAD FAILED: %s" % (ck, str(e)[:80]))
        continue
    print("\n===== %s =====" % Path(ck).parent.name)
    print("%-12s | %6s %6s %6s | %6s %6s %6s | %6s %6s" % (
        "clip", "m->GT", "m->tgt", "m_mot", "w->GT", "w->tgt", "w_mot", "dGT", "dtgt"))

    acc = []
    for v in CLIPS:
        f = sorted((VR / v).glob("*.png"))
        if len(f) < 20:
            continue
        idxs = np.linspace(0, len(f) - 9, N).astype(int)
        ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
        rows = []
        for L in idxs:
            A = ld(f[L]); B = ld(f[L + 8]); G = ld(f[L + 4])
            IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + 8].name); IG = ld(IR / v / f[L + 4].name)
            with torch.inference_mode():
                out = m(A, IA, B, IB, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
                f01 = m.spynet(A, B); f10 = m.spynet(B, A)
                W0v = flow_warp(A, -0.5 * f01); WNv = flow_warp(B, -0.5 * f10)
                W0i = flow_warp(IA, -0.5 * f01); WNi = flow_warp(IB, -0.5 * f10)
            warpT = ftgt((0.5 * W0v + 0.5 * WNv).clamp(0, 1),
                         (0.5 * W0i + 0.5 * WNi).clamp(0, 1))
            T = ftgt(G, IG)
            mm = (G - 0.5 * (A + B)).abs().mean(dim=1, keepdim=True)
            msk = mm > torch.quantile(mm.flatten(), 0.90)
            rows.append((psnr(out, G), psnr(out, T), psnr(out, T, msk),
                         psnr(warpT, G), psnr(warpT, T), psnr(warpT, T, msk)))
            del out, warpT, T, A, B, G, IA, IB, IG
            torch.cuda.empty_cache()
        r = np.array(rows).mean(axis=0)
        print("%-12s | %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f | %+6.2f %+6.2f" % (
            v, r[0], r[1], r[2], r[3], r[4], r[5], r[3] - r[0], r[4] - r[1]))
        acc.append(r)
    r = np.array(acc).mean(axis=0)
    print("%-12s | %6.2f %6.2f %6.2f | %6.2f %6.2f %6.2f | %+6.2f %+6.2f  <== MEAN" % tuple(
        ["MEAN"] + list(r) + [r[3] - r[0], r[4] - r[1]]))
    del m
    torch.cuda.empty_cache()
