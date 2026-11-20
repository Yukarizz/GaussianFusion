"""What did the layer stack actually become?

The loss cannot answer this: it is dominated by the baseline, and the module
only has to not make it worse.  This reads the module's own state on a real
pair and prints the three quantities that decide whether BFF-T did anything:

  alpha   opacity the stack gave its surface layers (0 = still an identity)
  a_med   opacity of the medium layer, and where it sits
  src     fraction of layers handed to the infrared

Run it on a smoke clip and on a clean one: the claim is that the second number
is scene-dependent, not a constant.
"""
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'
ckpt = sys.argv[1] if len(sys.argv) > 1 else 'save/run_tri/epoch_3.pth'
scenes = sys.argv[2].split(',') if len(sys.argv) > 2 else ['0117_1620', '0111_1716']

m = load_model(ckpt, 'configs/train/train-m3svd-tri.yaml', dev).eval()


def load(s, mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(os.path.join(D, sub, s, '%06d.png' % i))
                .convert('RGB')).unsqueeze(0).to(dev)


for s in scenes:
    v0, i0, v1, i1 = load(s, 'vis', 1), load(s, 'ir', 1), load(s, 'vis', 9), load(s, 'ir', 9)
    print('--- %s' % s)
    print('  tau   a_mean  a_max   a_med   T      src_ir  d(base)')
    for t in (0.3, 0.5, 0.7):
        with torch.inference_mode():
            out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=t)
        st = m.tri.bff._last
        base = m._warp_base
        d = (out - base).abs()
        print('  %.1f   %.4f  %.4f  %.5f  %.4f  %.3f   max %.4f  mean %.5f'
              % (t, st['alpha'].mean(), st['alpha'].max(), st['med'].mean(),
                 st['T'].mean(), st['idx'].float().mean(),
                 d.max(), d.mean()))
    a = m.tri.bff._last['alpha']
    print('  alpha per layer: %s' % np.array2string(
        a.mean(dim=(0, 2, 3)).cpu().numpy(), precision=4))
    print('  alpha coverage (any layer > 0.05): %.1f%%'
          % (100 * (a.amax(dim=1) > 0.05).float().mean()))
