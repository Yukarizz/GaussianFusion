"""Why does TSM's parabolic displacement get no gradient?

The elastic check said acc_head's bias receives exactly 0 while od_head's
receives 5e-5, and both come out of the same generators() call.  So the
difference is downstream: du is added to both warps, od reaches the layer
stack.  This prints the gradient at each hop.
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


def load(m, i, p=320):
    sub = 'visible_Enhance' if m == 'vis' else 'infrared_Enhance'
    x = to_t(Image.open(os.path.join(D, sub, S, '%06d.png' % i)).convert('RGB'))
    x = x.unsqueeze(0)
    h, w = x.shape[-2:]
    return x[:, :, h // 2 - p // 2:h // 2 + p // 2,
             w // 2 - p // 2:w // 2 + p // 2].to(dev)


m = load_model('save/run_base2/epoch_3.pth',
               'configs/train/train-m3svd-tri.yaml', dev).train()
v0, i0, v1, i1 = load('vis', 1), load('ir', 1), load('vis', 9), load('ir', 9)
g = torch.max(load('vis', 5), load('ir', 5))

out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
loss = ((out - g) ** 2).mean()
for name in ('_tri_du', '_tri_T', '_tri_med', '_warp_base'):
    t = getattr(m, name, None)
    print('%-12s requires_grad %s' % (name, getattr(t, 'requires_grad', 'n/a')))
    if isinstance(t, torch.Tensor) and t.requires_grad:
        t.retain_grad()
loss.backward()

for name in ('_tri_du', '_tri_T', '_tri_med', '_warp_base'):
    t = getattr(m, name, None)
    if isinstance(t, torch.Tensor):
        print('%-12s grad %s  requires_grad %s'
              % (name, 'None' if t.grad is None else '%.3e' % t.grad.abs().max(),
                 t.requires_grad))
print('warp_residual', m.warp_residual, ' base_fuse', m.base_fuse)
