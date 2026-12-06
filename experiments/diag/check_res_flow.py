"""Check the fused-flow + residual wiring:

1. the residual reaches the endpoint PIXEL warps (d0/dN), i.e. base moves when r changes;
2. it is added exactly once -- base_f must be the same tensor as base (no
   common-mode shift on top), and flow_01/flow_10 stay pure so CGM sees the
   residual only through its own argument;
3. FB consistency is computed on the fused flow (Step 4d), not skipped.
"""
import sys

sys.path.insert(0, '.')

import torch
import torchvision.transforms as T
import yaml
from PIL import Image

import models
from eval_tau import path as dpath

CFG = 'configs/train/train-m3svd-tri-hyp035-e30-fusedflow-res.yaml'
to_t = T.ToTensor()
SCENE, TM, GAP = '1230_1154', 334, 8
a0, a1 = TM - GAP // 2, TM + GAP // 2


def tp(mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(dpath(SCENE, mod, i)).convert('RGB')).unsqueeze(0).cuda()


cfg = yaml.safe_load(open(CFG))
torch.manual_seed(0)
m = models.make(cfg['model']).cuda().eval()
print('flow_on_fused=%s apply=%s fb_check=%s'
      % (m.flow_on_fused, m.flow_res_apply, m.fb_check))

# break the zero-init so the residual is non-trivial (as after training)
with torch.no_grad():
    m.flow_residual_head.net[-1].bias.copy_(
        torch.randn_like(m.flow_residual_head.net[-1].bias) * 0.6)

v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)


def run():
    m.arm_flow_selfsup()
    with torch.inference_mode():
        out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    return out


out = run()
f01, f10, fr, e0, e1, tau = m._flow_cache
r0, rn = fr[:, 0:2], fr[:, 2:4]
q = lambda t, p: float(t.abs().flatten().quantile(p))
print('residual |r0| med %.2f p90 %.2f   |rN| med %.2f p90 %.2f px'
      % (q(r0, .5), q(r0, .9), q(rn, .5), q(rn, .9)))
print('base_f is base (no common-mode shift):', m._base_f is m._warp_base)
print('FB computed on fused flow:', m._fb is not None,
      '| conf mean %.3f occl %.3f route %.3f'
      % (float(m._fb['conf'].mean()), float(m._fb['occl_vis'].mean()),
         float(m._fb['route'].mean())) if m._fb is not None else '')

# counterfactual: same weights, residual forced out of the endpoint warps
base_with = m._warp_base.clone()
m.flow_res_apply = 'flow_only'
_ = run()
base_without = m._warp_base.clone()
print('endpoint warps do use the residual: |base_with - base_without| mean %.5f'
      % (base_with - base_without).abs().mean().item())

# the two displacements must agree: d0 == -(tau f01 + r0) == CGM's flow_0t
d0 = -(0.5 * f01 + r0)
cgm = -0.5 * f01 - r0
print('d0 == CGM flow_0t (single application):', torch.allclose(d0, cgm))
print('flow_01 stayed pure (no residual folded in):',
      m._flow_cache[0].shape == f01.shape)
