"""How much do the two endpoint warps get pulled apart before fusion?"""
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '.')
from demo_fusion import load_model
from eval_tau import path as dpath

to_t = T.ToTensor()
m = load_model('save/run_scratch_hyp035/epoch_30.pth',
               'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()
s, t, gap = '1230_1154', 334, 8
a0, a1 = t - gap // 2, t + gap // 2
ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
m.arm_flow_selfsup()
with torch.inference_mode():
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)

du = getattr(m, '_tri_du', None)
print('warp_residual:', m.warp_residual, ' tri_du_mode:', getattr(m, 'tri_du_mode', None))
print('rife_flow_abs:', round(m._temporal_stats.get('rife_flow_abs', -1), 3))
y0, x0, h, w = 292, 125, 62, 178
if du is not None:
    d = du.float()
    n = d.norm(dim=1)[0].cpu().numpy()
    print('|du| full frame: mean %.3f  median %.3f  p90 %.3f  max %.3f px'
          % (n.mean(), np.median(n), np.quantile(n, .9), n.max()))
    c = n[y0:y0 + h, x0:x0 + w]
    print('|du| in the text crop: median %.3f p90 %.3f  -> endpoints apart by 2|du| = %.2f px'
          % (np.median(c), np.quantile(c, .9), 2 * np.median(c)))
    dc = d[0, :, y0:y0 + h, x0:x0 + w].cpu().numpy()
    print('du in crop, per-axis median (dy,dx) = (%.2f, %.2f)'
          % (np.median(dc[0]), np.median(dc[1])))
print('temporal stats of interest:',
      {k: round(float(v), 4) for k, v in m._temporal_stats.items()
       if k.startswith(('tri_', 'mask_', 'ur_', 'refine_'))})
