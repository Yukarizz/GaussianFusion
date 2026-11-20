"""Does the tri module actually move?

Two things have to hold at once, and they pull in opposite directions:

  floor    the output at step 0 must equal the baseline, otherwise every
           number afterwards is measured against a moved floor;
  gradient every module parameter must receive a non-zero gradient at step 0,
           otherwise "equal to the baseline" is not a floor but a frozen state.

The first version got the floor by multiplying the whole branch by a scalar
gate initialised to 0.  That satisfies the floor and violates the second
condition completely -- dL/d(branch) is multiplied by the same 0, so nothing
can ever leave zero.  One epoch of real training moved all 16 parameters by
exactly 0.0.  This script is the check that catches that class of mistake: it
prints both halves, so a module that is merely frozen cannot pass.
"""
import os
import sys

import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'


def pth(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, s, '%06d.png' % i)


def load(s, m, i, p=320):
    x = to_t(Image.open(pth(s, m, i)).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    y0, x0 = h // 2 - p // 2, w // 2 - p // 2
    return x[:, :, y0:y0 + p, x0:x0 + p].to(dev)


m = load_model('save/run_base2/epoch_3.pth',
               'configs/train/train-m3svd-tri.yaml', dev).train()

for scene in ('0117_1620', '0111_1716'):
    v0, i0 = load(scene, 'vis', 1), load(scene, 'ir', 1)
    v1, i1 = load(scene, 'vis', 9), load(scene, 'ir', 9)
    with torch.cuda.amp.autocast():
        m.tri_module = False
        base = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5).float()
        m.tri_module = True
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5).float()
    d = (out - base).abs()
    print('%-10s floor: max|tri-base| %.2e  mean %.2e  (PSNR drop %.4f dB)'
          % (scene, d.max(), d.mean(),
             10 * torch.log10(1.0 / (d.pow(2).mean() + 1e-12))))

# gradients at step 0, batch 2, tau different per sample
v0, i0 = load('0117_1620', 'vis', 1), load('0117_1620', 'ir', 1)
v1, i1 = load('0117_1620', 'vis', 9), load('0117_1620', 'ir', 9)
gv, gi = load('0117_1620', 'vis', 5), load('0117_1620', 'ir', 5)
rep = lambda x: x.repeat(2, 1, 1, 1)
tau = torch.tensor([0.35, 0.65], device=dev)
with torch.cuda.amp.autocast():
    out = m(rep(v0), rep(i0), rep(v1), rep(i1), scale=(1.0, 1.0), tau=tau)
    loss = ((out.float() - torch.max(rep(gv), rep(gi))) ** 2).mean()
loss.backward()

print()
print('gradients at step 0 (every line must be > 0):')
frozen = []
for n, p in m.named_parameters():
    if not n.startswith('tri.') or p.grad is None:
        continue
    g = p.grad.abs().max().item()
    if p.numel() <= 4:
        print('  %-32s grad %.3e' % (n, g))
    if g < 1e-12:
        frozen.append(n)
tot = sum(p.grad.abs().sum().item() for n, p in m.named_parameters()
          if n.startswith('tri.') and p.grad is not None)
print('  total |grad| over module: %.3e' % tot)
print()
print('frozen module parameters: %d' % len(frozen))
for n in frozen:
    print('   ', n)
print('OK' if not frozen else 'FAIL: the module is a frozen identity')
