"""Is the per-Gaussian opacity head actually moving off its identity init?

op_v1 warm-starts at alpha=sigmoid(0+alpha_bias)=0.982, which is exactly the
old "every contributor weighs the same" behaviour. If after one epoch the
alphas are still piled near 0.982, the renderer has not changed at all and the
flat ghost number is a starvation symptom, not a wrong-idea symptom.
"""
import sys, argparse, torch, yaml, numpy as np
sys.path.insert(0, ".")
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_op_v1/epoch_1.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-op.yaml')
ap.add_argument('--gpu', default='0')
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381)]
VR = Path("data/M3SVD/test/visible_Enhance")
IR = Path("data/M3SVD/test/infrared_Enhance")


def ld(p):
    return to_t(Image.open(p).convert('RGB'))[None].to(dev)


def build(opacity_head):
    cfg = yaml.safe_load(open(args.cfg))
    cfg['model']['opacity_head'] = opacity_head
    m = models.make(cfg['model']).to(dev)
    d = torch.load(args.ckpt, map_location='cpu')
    sd = d['model'] if isinstance(d, dict) and 'model' in d else d
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith('conv_opacity') or opacity_head}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


tau = torch.tensor([0.5], device=dev)
m_on = build(True)
m_off = build(False)

print('%-12s %8s %8s %8s %10s' % ('clip', 'a_mean', 'a_half', 'a_std', 'max|on-off|'))
print('-' * 54)
allw, alld = [], []
with torch.inference_mode():
    for vid, idx in SEGS:
        f = sorted((VR / vid).glob('*.png'))
        A, B, G = ld(f[idx]), ld(f[idx + 8]), ld(f[idx + 4])
        IA, IB = ld(IR / vid / f[idx].name), ld(IR / vid / f[idx + 8].name)
        o_on = m_on(A, IA, B, IB, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        o_off = m_off(A, IA, B, IB, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
        a_mean = m_on._alpha_mean
        a_half = m_on._alpha_half
        # per-Gaussian raw alpha (the tensor the reg would see)
        st = m_on._debug_stats or {}
        a_std = st.get('opacity_std', float('nan'))
        print('%-12s %8.4f %8.4f %8.4f %10.2e'
              % (vid, a_mean, a_half, a_std, (o_on - o_off).abs().max()))
        alld.append((o_on - o_off).abs().mean().item())

# what does alpha look like right now? pull it out directly.
cfg = yaml.safe_load(open(args.cfg))
m = build(True)
f = sorted((VR / '1207_1712').glob('*.png'))
A, B = ld(f[450]), ld(f[458])
IA, IB = ld(IR / '1207_1712' / f[450].name), ld(IR / '1207_1712' / f[458].name)
cap = {}


class Cap(torch.nn.Module):
    def forward(self, x):
        cap['op'] = x
        return x


m.conv_opacity = torch.nn.Sequential(m.conv_opacity, Cap())
with torch.inference_mode():
    m(A, IA, B, IB, scale=(1.0, 1.0), tau=tau)
raw = torch.sigmoid(cap['op'].float().reshape(-1) + m.alpha_bias).cpu().numpy()
print('\nraw alpha quantiles:',
      ' '.join('%.3f' % np.quantile(raw, q) for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)))
print('mean=%.4f std=%.4f  frac(0.15-0.85)=%.4f  frac>0.95=%.4f  frac<0.05=%.4f'
      % (raw.mean(), raw.std(), ((raw > 0.15) & (raw < 0.85)).mean(),
         (raw > 0.95).mean(), (raw < 0.05).mean()))
print('identity init would give a single spike at sigmoid(4.0)=%.4f' % (1 / (1 + np.exp(-4.0))))
print('\nmean |on - off| over clips: %s' % ['%.2e' % d for d in alld])
