"""Where does the output difference actually come from?

tri - base is +0.634 dB on this pair, but the warp-level effect of the flow
correction is only +0.006 dB and the layer stack is an exact identity.  Those
three cannot all be true unless something else in the branch moves the image,
so this decomposes it module by module instead of attributing it by elimination.

  A  tri off                          -> the baseline
  B  tri on                           -> all three
  C  tri on, BFEC gate 0              -> TSM only (du, T)
  D  tri on, TSM displacement 0       -> BFEC only (flow)

Also prints whether the correction is a structured field or a saturated
constant, because a saturated tanh is a sign map, not a regression.
"""
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'
scene = sys.argv[1] if len(sys.argv) > 1 else '0117_1620'
tau = 0.5


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(os.path.join(D, sub, scene, '%06d.png' % i))
                .convert('RGB')).unsqueeze(0).to(dev)


def psnr(a, b):
    return 10.0 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


v0, i0 = ld('vis', 1), ld('ir', 1)
v1, i1 = ld('vis', 9), ld('ir', 9)
gt = torch.max(luma(ld('vis', 5)), luma(ld('ir', 5)))

m = load_model('save/run_tri/epoch_3.pth', 'configs/train/train-m3svd-tri.yaml', dev).eval()
tt = torch.tensor([tau], device=dev)

rec = {}
_orig = m.tri.correct_flow


def _spy(*a, **k):
    out = _orig(*a, **k)
    rec['u01'], rec['u01c'], rec['med'] = a[4], out[0], out[2]
    return out


m.tri.correct_flow = _spy

res = {}


def run(tag):
    with torch.inference_mode():
        res[tag] = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()


run('B')
df = (rec['u01c'] - rec['u01'])
dfn = df.norm(dim=1, keepdim=True)

run0_gate = float(m.tri.bfec.gate)
with torch.no_grad():
    m.tri.bfec.gate.fill_(0.0)
run('C')
with torch.no_grad():
    m.tri.bfec.gate.fill_(run0_gate)

acc_w = m.tri.tsm.acc_head[-1].weight.detach().clone()
acc_b = m.tri.tsm.acc_head[-1].bias.detach().clone()
with torch.no_grad():
    m.tri.tsm.acc_head[-1].weight.zero_()
    m.tri.tsm.acc_head[-1].bias.zero_()
run('D')
with torch.no_grad():
    m.tri.tsm.acc_head[-1].weight.copy_(acc_w)
    m.tri.tsm.acc_head[-1].bias.copy_(acc_b)

m.tri_module = False
run('A')
m.tri_module = True

p = {k: psnr(luma(v).clamp(0, 1), gt) for k, v in res.items()}
print('scene %s  tau %.1f' % (scene, tau))
print('A tri off          %.4f dB' % p['A'])
print('B tri on           %.4f dB   (%+.4f vs A)' % (p['B'], p['B'] - p['A']))
print('C BFEC gate 0      %.4f dB   (%+.4f vs A)  <- TSM alone' % (p['C'], p['C'] - p['A']))
print('D TSM disp 0       %.4f dB   (%+.4f vs A)  <- BFEC alone' % (p['D'], p['D'] - p['A']))
print('   A->C vs A->B differ by max %.4f' % float((res['C'] - res['B']).abs().max()))

print()
print('BFEC correction field, |df| in px:')
print('   max %.3f   mean %.3f   std over space %.3f'
      % (dfn.max(), dfn.mean(), dfn.std()))
print('   per-component mean  %s' % np.array2string(
    df.mean(dim=(0, 2, 3)).cpu().numpy(), precision=3))
print('   per-component std   %s' % np.array2string(
    df.std(dim=(0, 2, 3)).cpu().numpy(), precision=3))
cap = float(run0_gate) * 2.0
print('   saturation cap %.3f px/comp, gate %.4f' % (cap, run0_gate))
sat = (df.abs() > 0.95 * cap).float().mean()
print('   fraction of components within 5%% of the cap: %.1f%%' % (100 * float(sat)))

# is the correction aligned with the medium, i.e. is it doing what it claims?
mm = rec['med']
fz = dfn - dfn.mean()
mz = mm - mm.mean()
c = float((fz * mz).mean() / (fz.std() * mz.std() + 1e-9))
print('   corr(|df|, med) over space: %+.3f' % c)
