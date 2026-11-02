"""Where, exactly, does the model lose to plain averaging?

The 120-sample protocol (seed 0, n_per_video 4, interval 4) says blend scores
LPIPS 0.0243 / ->gt 33.778 while the model scores 0.0954 / 21.484. Averaging the
two anchors wins by 12.3 dB and by a factor of four in LPIPS -- far more than the
0.93 dB / 0.0016 seen on the five large-motion clips. The difference has to come
from the sample mix, so this probe re-runs the same protocol and splits the
result by anchor interval position (tau) and by observed motion, reporting the
model and the average side by side.

If blend wins in every bucket, then the pipeline is not merely weak on the hard
cases -- it is dominated by a zero-parameter baseline across the whole test set,
and any claim about the method has to be scoped to the specific regime where
double exposure visibly fails.
"""
import sys, os, numpy as np, torch, yaml, kornia, lpips
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image
from torchvision import transforms
import models

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
NP_VID, INT, SEED = 4, 4, 0
CK = sys.argv[1] if len(sys.argv) > 1 else 'save/run_ml2_v1/epoch_3.pth'
CF = sys.argv[2] if len(sys.argv) > 2 else 'configs/train/train-m3svd-ml2.yaml'
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
LP = lpips.LPIPS(net='alex', verbose=False).eval().to(dev)

cfg = yaml.safe_load(open(CF))
m = models.make(cfg['model']).to(dev)
sd = torch.load(CK, map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
m.load_state_dict(sd, strict=False); m.eval()

np.random.seed(SEED)
videos = sorted(d.name for d in VR.iterdir() if d.is_dir() and (IRDIR / d.name).is_dir())

rows = []
for video in videos:
    vf = sorted((VR / video).glob('*.png'))
    irn = {p.name for p in (IRDIR / video).glob('*.png')}
    if len(vf) <= INT + 1:
        continue
    for _ in range(NP_VID):
        left = int(np.random.randint(0, len(vf) - INT - 1))
        k = int(np.random.randint(1, INT))
        tau = k / INT
        f0, f1, fg = vf[left], vf[left + INT], vf[left + k]
        if not {f0.name, f1.name, fg.name} <= irn:
            continue
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
        a, b = ld(f0), ld(f1)
        ia, ib = ld(IRDIR / video / f0.name), ld(IRDIR / video / f1.name)
        g = ld(fg)
        tt = torch.tensor([tau], device=dev)
        with torch.inference_mode():
            o = m(a, ia, b, ib, scale=(1.0, 1.0), tau=tt).clamp(0, 1)
            blend = ((1 - tau) * a + tau * b).clamp(0, 1)
            f01 = m.spynet(a, b)
            mv = float(f01.norm(dim=1).mean().item())
            lo = float(LP(o * 2 - 1, g * 2 - 1).item())
            lb = float(LP(blend * 2 - 1, g * 2 - 1).item())
            go = float(-10 * torch.log10(((o - g) ** 2).mean() + 1e-12))
            gb = float(-10 * torch.log10(((blend - g) ** 2).mean() + 1e-12))
            win = float(((o - g).abs() < (blend - g).abs()).float().mean().item())
        rows.append((video, tau, mv, lo, lb, go, gb, win))

COLS = ['v', 'tau', 'mv', 'lo', 'lb', 'go', 'gb', 'win']
R = {k: np.array([r[i] for r in rows]) for i, k in enumerate(COLS)}

print('n = %d samples   (protocol: n_per_video 4, interval 4, seed 0)' % len(rows))
print()
print('%-13s %4s %8s %8s %8s %8s %8s' %
      ('bucket', 'n', 'LPIPS_m', 'LPIPS_b', '->gt_m', '->gt_b', 'win%'))
print('%-13s %4d %8.4f %8.4f %8.3f %8.3f %7.1f%%' %
      ('ALL', len(rows), R['lo'].mean(), R['lb'].mean(),
       R['go'].mean(), R['gb'].mean(), R['win'].mean() * 100))

print()
for lo, hi, nm in ((0, 0.34, 'tau 0.25'), (0.34, 0.67, 'tau 0.50'), (0.67, 1.1, 'tau 0.75')):
    s = (R['tau'] > lo) & (R['tau'] <= hi)
    if s.sum() == 0:
        continue
    print('%-13s %4d %8.4f %8.4f %8.3f %8.3f %7.1f%%' %
          (nm, s.sum(), R['lo'][s].mean(), R['lb'][s].mean(),
           R['go'][s].mean(), R['gb'][s].mean(), R['win'][s].mean() * 100))

print()
qs = np.quantile(R['mv'], [0, 1 / 3, 2 / 3, 1.0])
for i, nm in enumerate(['flow low', 'flow mid', 'flow high']):
    s = (R['mv'] >= qs[i]) & (R['mv'] <= qs[i + 1])
    print('%-13s %4d %8.4f %8.4f %8.3f %8.3f %7.1f%%  |f01|~%.1fpx' %
          (nm, s.sum(), R['lo'][s].mean(), R['lb'][s].mean(),
           R['go'][s].mean(), R['gb'][s].mean(), R['win'][s].mean() * 100,
           R['mv'][s].mean()))

print()
n_model_better = int((R['lo'] < R['lb']).sum())
print('samples where model beats blend in LPIPS : %d / %d' % (n_model_better, len(rows)))
print('samples where model beats blend in ->gt  : %d / %d'
      % (int((R['go'] > R['gb']).sum()), len(rows)))
print('corr(LPIPS_blend, ->gt_blend) = %+.3f' % np.corrcoef(R['lb'], R['gb'])[0, 1])
print()
print('5-clip reference: model 0.2090/19.037   blend 0.2106/19.963')
