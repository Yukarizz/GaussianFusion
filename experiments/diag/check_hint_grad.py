"""Does the additive hint branch actually learn, or is it a zero deadlock?

Zero-initialised projection + zero gate = nothing moves.  Zero projection + OPEN
gate = exact floor (output is zero) and a real gradient into the projection.  This
prints both, plus one manual optimiser step to show the gate picks up signal.
"""
import glob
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
P = 320


def ld(s, m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    fs = sorted(glob.glob(os.path.join(D, sub, s, '*.png')))
    i = max(1, min(i, len(fs)))
    x = to_t(Image.open(fs[i - 1]).convert('RGB')).unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - P // 2:h // 2 + P // 2,
             w // 2 - P // 2:w // 2 + P // 2].to(dev)


def L(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


m = load_model('save/run_base2/epoch_3.pth', 'configs/train/train-m3svd-tri-v2.yaml', dev).train()
for n, p in m.named_parameters():
    p.requires_grad_(n.startswith(('focus_gate', 'hint_proj')))

v0, i0 = ld('0115_1829', 'vis', 1), ld('0115_1829', 'ir', 1)
v1, i1 = ld('0115_1829', 'vis', 9), ld('0115_1829', 'ir', 9)
gt = torch.max(L(ld('0115_1829', 'vis', 5)), L(ld('0115_1829', 'ir', 5)))
tau = torch.tensor([0.5], device=dev)


def step():
    with torch.cuda.amp.autocast():
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tau)
        loss = ((out.float() - gt) ** 2).mean()
    m.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss)


loss = step()
print('step 0  loss %.6f   focus_gate %.3f' % (loss, float(m.focus_gate)))
for n, p in m.named_parameters():
    if p.grad is not None and p.grad.abs().sum() > 0:
        print('  %-34s |grad| %.3e' % (n, p.grad.abs().sum()))

opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=5e-4)
opt.step()
loss = step()
g = [float(m.hint_proj[k][-1].weight.abs().max()) for k in ('vis', 'ir')]
print('\nafter 1 step:  hint_proj out-weight %.3e / %.3e   focus_gate |grad| %.3e'
      % (g[0], g[1], float(m.focus_gate.grad.abs().sum())))
print('loss %.6f' % loss)
