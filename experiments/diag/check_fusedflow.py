import sys
sys.path.insert(0, '.')

import numpy as np
import torch
import torchvision.transforms as T
import yaml
from PIL import Image

import models
from eval_tau import path as dpath

CFG = 'configs/train/train-m3svd-tri-hyp035-e30-fusedflow.yaml'
to_t = T.ToTensor()
SCENE, TM, GAP = '1230_1154', 334, 8
a0, a1 = TM - GAP // 2, TM + GAP // 2


def tp(mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(dpath(SCENE, mod, i)).convert('RGB')).unsqueeze(0).cuda()


cfg = yaml.safe_load(open(CFG))
m = models.make(cfg['model']).cuda().eval()
print('flow_on_fused =', m.flow_on_fused, '| apply =', m.flow_res_apply)

v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)
m.arm_flow_selfsup()
with torch.inference_mode():
    out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)

ep = m.get_ep_pair()
st = m._temporal_stats
print('ep_pair:', None if ep is None else [tuple(t.shape) for t in ep])
print('stats: flow_on_fused=%s flow_fused_abs=%.3f'
      % (st.get('flow_on_fused'), st.get('flow_fused_abs', -1)))
print('cache[3] is ep0 :', m._flow_cache is not None
      and torch.equal(m._flow_cache[3], ep[0]) if ep is not None else 'no cache')

# the cached flow must be RIFE(ep0, epN), not RIFE(vis_0, vis_N)
if ep is not None:
    with torch.inference_mode():
        f_new = m.rife(ep[0], ep[1], torch.full((1,), 0.5, device='cuda'))
        f_old = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
    c = m._flow_cache[0]
    print('cached == RIFE(ep0,epN) :', torch.allclose(c, f_new[0], atol=1e-5))
    print('|fused - visible flow| med %.2f px  p90 %.2f px'
          % ((c - f_old[0]).abs().mean().item(),
             (c - f_old[0]).abs().flatten().quantile(0.9).item()))
    print('ep0 vs maxY(vis0,ir0) max diff:',
          (ep[0] - m._maxy_fuse(v0, i0)).abs().max().item())
print('out', tuple(out.shape), 'mean %.4f' % out.mean().item())
