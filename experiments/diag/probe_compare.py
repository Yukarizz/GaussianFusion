"""Side-by-side comparison of checkpoints on the fixed large-motion clips.

Reports the four numbers that matter for the ghosting complaint:
    ghost%      closer to the naive double exposure than to the ground truth
    sharp_mot   gradient energy held in motion regions (1.0 = as sharp as target)
    sharp_sta   same in static regions
    ->GT / ->tgt
"""
import sys, argparse, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

ap = argparse.ArgumentParser()
ap.add_argument('--models', default='save/run_flow_v1/epoch_8.pth:configs/train/train-m3svd-flow.yaml,save/run_inj_v1/epoch_8.pth:configs/train/train-m3svd-inj.yaml')
ap.add_argument('--gpu', default='1')
args = ap.parse_args()

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def gmap(x):
    gy = (x[:, :, 1:, :] - x[:, :, :-1, :]).abs()[..., :, :-1]
    gx = (x[:, :, :, 1:] - x[:, :, :, :-1]).abs()[..., :-1, :]
    return 0.5 * (gy + gx)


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
    import os
    _mu = float(os.environ.get('REFINE_MU', '0'))
    if _mu > 0:
        m.refine_mu = _mu
        m.refine_cue = os.environ.get('REFINE_CUE', 'xmodal')
        m.refine_gate_ref = float(os.environ.get('REFINE_GATE_REF', '1.5'))
    return m


tau = torch.tensor([0.5], device=dev)
print("%-28s %8s %10s %10s %8s %8s" % ("checkpoint", "ghost%", "sharp_mot", "sharp_sta", "->GT", "->tgt"))
print("-" * 78)
for spec in args.models.split(','):
    ck, cfgp = spec.split(':')
    try:
        m = load(cfgp, ck)
    except Exception as e:
        print("%-28s LOAD FAILED: %s" % (ck[:28], str(e)[:60]))
        continue
    rows = []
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
        eg = (o - g).abs().mean(dim=1, keepdim=True)
        eb = (o - blend).abs().mean(dim=1, keepdim=True)
        mm = mot[:, :, :-1, :-1].expand_as(gmap(o))
        ss = sta[:, :, :-1, :-1].expand_as(gmap(o))
        rows.append(((eb < eg)[mot].float().mean().item() * 100,
                     gmap(o)[mm].mean().item() / max(gmap(T)[mm].mean().item(), 1e-8),
                     gmap(o)[ss].mean().item() / max(gmap(T)[ss].mean().item(), 1e-8),
                     (-10 * torch.log10(((o - g) ** 2).mean())).item(),
                     (-10 * torch.log10(((o - T) ** 2).mean())).item()))
    r = np.array(rows).mean(axis=0)
    print("%-28s %7.1f%% %10.3f %10.3f %8.3f %8.3f" % (Path(ck).parent.name, *r))
    del m
    torch.cuda.empty_cache()
