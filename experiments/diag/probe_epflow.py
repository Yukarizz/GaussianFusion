"""Which checkpoint carries a *differential* endpoint residual?

The two runs differ only in where the learned flow residual is applied:
  hyp035    : endpoints  (r0 on frame 0, rN on frame N)  -> can ghost an average
  fresfused : fused      (only the common part 0.5(r0+rN) survives)
So the 'learned residual at the endpoints' the user wants exists in hyp035.
This prints the magnitudes to confirm before drawing anything.
"""
import sys

sys.path.insert(0, '.')

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

from demo_fusion import load_model
from eval_tau import path as dpath

to_t = T.ToTensor()
SCENE, TM, GAP = '1230_1154', 334, 8
a0, a1 = TM - GAP // 2, TM + GAP // 2


def tp(mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(dpath(SCENE, mod, i)).convert('RGB')).unsqueeze(0).cuda()


v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)

RUNS = [('hyp035', 'save/run_scratch_hyp035/epoch_30.pth',
         'configs/train/train-m3svd-tri-hyp035-e30.yaml'),
        ('fresfused', 'save/run_scratch_fresfused/epoch_30.pth',
         'configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml')]

for tag, ckpt, cfg in RUNS:
    m = load_model(ckpt, cfg, 'cuda').eval()
    m.arm_flow_selfsup()
    with torch.inference_mode():
        m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    c = m._flow_cache
    if c is None or c[2] is None:
        print('%-10s no flow cache (flow_res_apply=%s)' % (tag, m.flow_res_apply))
        del m
        torch.cuda.empty_cache()
        continue
    f01, f10, fr = c[0], c[1], c[2].float()
    r0, rn = fr[:, 0:2], fr[:, 2:4]
    q = lambda t, p: float(np.quantile(t.abs().reshape(-1).cpu().numpy(), p))
    print('%-10s apply=%-9s  |r0| med %.3f p99 %.3f   |rn| med %.3f p99 %.3f'
          % (tag, m.flow_res_apply, q(r0, .5), q(r0, .99), q(rn, .5), q(rn, .99)))
    print('%-10s |r0-rN| med %.3f p90 %.3f p99 %.3f   |mean(r0,rn)| med %.3f p90 %.3f'
          % ('', q(r0 - rn, .5), q(r0 - rn, .9), q(r0 - rn, .99),
             q(0.5 * (r0 + rn), .5), q(0.5 * (r0 + rn), .9)))
    # net endpoint displacement actually used to build tau
    tt = 0.5
    d0 = -(tt * f01 + r0)
    dn = -((1 - tt) * f10 + rn)
    print('%-10s endpoint disp |d0| med %.2f  |dN| med %.2f  (px)'
          % ('', q(d0, .5), q(dn, .5)))
    del m
    torch.cuda.empty_cache()
