"""Dump GT / base / refined crops so the ghosting can be judged by eye."""
import sys, os, torch, yaml, numpy as np, kornia
sys.path.insert(0, ".")
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

dev = "cuda"
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0114_1551", 381), ("0112_1732", 212)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")
OUT = Path("save/refine_cmp"); OUT.mkdir(parents=True, exist_ok=True)
CFG = "configs/train/train-m3svd-fres.yaml"
CK = "save/run_fres_v1/epoch_3.pth"


def load(mu):
    cfg = yaml.safe_load(open(CFG))
    m = models.make(cfg['model']).to(dev)
    d = torch.load(CK, map_location='cpu')
    sd = d['model'] if isinstance(d, dict) and 'model' in d else d
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    if mu > 0:
        m.refine_mu = mu
        m.refine_cue = os.environ.get('REFINE_CUE', 'xmodal')
        m.refine_gate_ref = float(os.environ.get('REFINE_GATE_REF', '1.5'))
    return m


m0 = load(0.0)
m1 = load(float(os.environ.get('REFINE_MU', '1.0')))
tau = torch.tensor([0.5], device=dev)

for v, L in SEGS:
    f = sorted((VR / v).glob("*.png"))
    ld = lambda p: to_t(Image.open(p).convert("RGB")).unsqueeze(0).to(dev)
    a, b, g = ld(f[L]), ld(f[L + 8]), ld(f[L + 4])
    ia, ib, ig = ld(IR / v / f[L].name), ld(IR / v / f[L + 8].name), ld(IR / v / f[L + 4].name)
    with torch.inference_mode():
        o0 = m0(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        o1 = m1(a, ia, b, ib, scale=(1.0, 1.0), tau=tau).clamp(0, 1)

    # crop around the strongest motion so the effect is actually visible
    mo = (g - 0.5 * (a + b)).abs().mean(dim=1, keepdim=True)
    sm = F.conv2d(mo, torch.ones(1, 1, 32, 32, device=dev), stride=32)
    idx = sm.flatten().argmax().item()
    cy, cx = divmod(idx, sm.shape[-1])
    ch = cw = 224
    y0 = int(min(max(cy * 32 - ch // 2, 0), g.shape[-2] - ch))
    x0 = int(min(max(cx * 32 - cw // 2, 0), g.shape[-1] - cw))
    sl = (slice(0, 1), slice(None), slice(y0, y0 + ch), slice(x0, x0 + cw))

    panels = [g[sl], o0[sl], o1[sl]]
    top = torch.cat([panels[0], panels[1], panels[2]], dim=3)
    full = torch.cat([g, o0, o1], dim=3)
    arr = (top[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.LANCZOS).save(
        OUT / ('%s_crop.png' % v))
    arr2 = (full[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr2).save(OUT / ('%s_full.png' % v))
    print('wrote', v, 'crop at', (x0, y0))
print('panels: [ GT | base | refined ]')
