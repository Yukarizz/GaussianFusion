"""One figure for the focus claim: where the hint points, and what changed there."""
import glob, os, sys
import numpy as np, torch, torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'; to_t = T.ToTensor(); D = 'data/M3SVD/test'
S = sys.argv[1] if len(sys.argv) > 1 else '0117_1620'
A0 = int(sys.argv[2]) if len(sys.argv) > 2 else 296
NEW = sys.argv[3] if len(sys.argv) > 3 else 'save/run_tri_v2/epoch_3.pth'
OLD = sys.argv[4] if len(sys.argv) > 4 else 'save/run_tri/epoch_3.pth'
CFG = 'configs/train/train-m3svd-tri-v2.yaml'


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, S, '*.png')))
    i = max(1, min(i, len(fs)))
    return to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0).to(dev)


def hp(x, k=3):
    return x - F.avg_pool2d(x, k, 1, k // 2)


v0, i0, v1, i1 = ld('vis', A0), ld('ir', A0), ld('vis', A0 + 8), ld('ir', A0 + 8)
gt = torch.max(luma(ld('vis', A0 + 4)), luma(ld('ir', A0 + 4)))
tt = torch.tensor([0.5], device=dev)

outs, foc = {}, None
for tag, ck in (('old', OLD), ('new', NEW)):
    m = load_model(ck, CFG, dev).eval()
    with torch.inference_mode():
        outs[tag] = luma(m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)).clamp(0, 1)
        if tag == 'new':
            foc = m.tri.bfec._focus['vis']

e_old, e_new = (outs['old'] - gt).abs(), (outs['new'] - gt).abs()
thr = torch.quantile(foc.flatten().float(), 0.90)
R = (foc >= thr).float()
keep = {}
for tag, e in (('old', e_old), ('new', e_new)):
    keep[tag] = float((hp(gt, 3).abs() * R).sum() / (hp(gt, 3).abs() * R).sum() * 0)
    g_o = (hp(outs[tag], 3).abs() * R).sum() / (R.sum() + 1e-6)
    g_t = (hp(gt, 3).abs() * R).sum() / (R.sum() + 1e-6)
    keep[tag] = float(g_o / (g_t + 1e-8))

fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
def sh(a, im, t, cm=None, v0_=None, v1_=None, cb=True):
    h = a.imshow(im, cmap=cm, vmin=v0_, vmax=v1_)
    a.set_title(t, fontsize=10); a.set_xticks([]); a.set_yticks([])
    if cb:
        fig.colorbar(h, ax=a, fraction=0.046, pad=0.012).ax.tick_params(labelsize=7)
sh(ax[0], foc[0, 0].cpu(), 'focus (visible flow dead, infrared moving)\nmean %.3f, top 10%% highlighted' % float(foc.mean()), 'magma', 0, 2)
sh(ax[1], e_old[0, 0].cpu(), '|output - truth|, before\nmean %.4f inside R %.4f' % (float(e_old.mean()), float((e_old * R).sum() / (R.sum() + 1e-6))), 'inferno', 0, 0.15)
sh(ax[2], e_new[0, 0].cpu(), '|output - truth|, after\nmean %.4f inside R %.4f' % (float(e_new.mean()), float((e_new * R).sum() / (R.sum() + 1e-6))), 'inferno', 0, 0.15)
a = ax[3]
a.bar([0, 1], [keep['old'], keep['new']], color=['#7f7f7f', '#d62728'], width=0.55)
a.set_xticks([0, 1]); a.set_xticklabels(['before', 'after'])
a.set_ylim(0, 1); a.grid(alpha=0.3, axis='y')
for k, v in enumerate([keep['old'], keep['new']]):
    a.annotate('%.2f' % v, (k, v), ha='center', va='bottom', fontsize=10)
a.set_title('structure kept inside R\n(high-freq energy vs truth)', fontsize=10)
fig.suptitle('%s  f%d/%d  hint region R = top 10%% of focus' % (S, A0, A0 + 8), fontsize=12)
fig.tight_layout()
fig.savefig('focus_region.png', dpi=150, facecolor='white')
print('structure kept  before %.3f  after %.3f' % (keep['old'], keep['new']))
print('err inside R    before %.4f  after %.4f' % (float((e_old * R).sum() / (R.sum() + 1e-6)), float((e_new * R).sum() / (R.sum() + 1e-6))))
print('wrote focus_region.png')
