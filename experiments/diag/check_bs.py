"""Batch-size check for the tri modules.

Everything so far was verified with B = 1, and B = 1 silently forgives a whole
class of broadcasting mistakes ([1,B,H,W] * [B,C,H,W] happens to line up).
This runs the real training forward with B = 2 and B = 3 and backprops, so the
crash after a multi-GPU launch cannot happen again.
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
S = '0117_1620'


def pth(m, i):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    return os.path.join(D, sub, S, '%06d.png' % i)


def load(m, i):
    x = to_t(Image.open(pth(m, i)).convert('RGB')).unsqueeze(0)
    # train.py crops to patch_size 320; full resolution OOMs long before the
    # shapes are checked, which is not what this script is for.
    h, w = x.shape[-2:]
    x = x[:, :, h // 2 - 160:h // 2 + 160, w // 2 - 160:w // 2 + 160]
    return x.to(dev)


m = load_model('save/run_base2/epoch_3.pth', 'configs/train/train-m3svd-tri.yaml', dev)
m.train()

v0, i0 = load('vis', 1), load('ir', 1)
v1, i1 = load('vis', 9), load('ir', 9)
gv, gi = load('vis', 5), load('ir', 5)

for B in (2, 3):
    rep = lambda x: x.repeat(B, 1, 1, 1)
    # different tau per sample, so any place that assumes a shared tau shows up
    tau = torch.linspace(0.35, 0.65, B, device=dev)
    # train.py runs the forward in autocast; fp32 here would OOM before it
    # could tell us anything about shapes.
    with torch.cuda.amp.autocast():
        out = m(rep(v0), rep(i0), rep(v1), rep(i1), scale=(1.0, 1.0), tau=tau)
        gt = torch.max(rep(gv), rep(gi))
        loss = ((out - gt) ** 2).mean() + 0.1 * m.tri.tsm.smooth.abs()
    loss.backward()
    tot = sum(p.grad.abs().sum().item() for _, p in m.named_parameters()
              if p.grad is not None and _.startswith('tri.'))
    print('B=%d  out %s  loss %.6f  tri grad L1 %.3e'
          % (B, tuple(out.shape), loss.item(), tot))
    m.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()

# the tau each sample used must survive into the stats, not be averaged away
print('stats', {k: round(v, 4) for k, v in m._temporal_stats.items()
                if k.startswith('tri_')})
print('OK')
