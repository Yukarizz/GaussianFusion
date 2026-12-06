"""Does flow_res_apply: fused put the residual on the fused frame only?"""
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '.')
import models.gaussian_fusion as GF
from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np

to_t = T.ToTensor()
import argparse
ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', default='save/run_scratch_fresfused/epoch_1.pth')
ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml')
A = ap.parse_args()
m = load_model(A.ckpt, A.cfg, 'cuda').eval()
print('ckpt', A.ckpt)
print('residual_flow', m.residual_flow, 'flow_res_apply', m.flow_res_apply,
      'has head', hasattr(m, 'flow_residual_head'))
s, t, gap = '1230_1154', 334, 8
a0, a1 = t - gap // 2, t + gap // 2
ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
y0, x0, h, w = 292, 125, 62, 178
rec = []
orig = GF.flow_warp
def spy(src, flow, *a, **kw):
    out = orig(src, flow, *a, **kw)
    rec.append((float(flow.abs().mean()), float(flow.abs().max()), out.detach().float().clone()))
    return out
GF.flow_warp = spy
with torch.inference_mode():
    f01, f10 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
    m.arm_flow_selfsup()
    out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    base = m._warp_base.float().clamp(0, 1)
GF.flow_warp = orig
print('expected tau|f01| %.3f  (1-tau)|f10| %.3f' % (0.5 * float(f01.abs().mean()),
                                                    0.5 * float(f10.abs().mean())))
for k, (fa, fm, _) in enumerate(rec):
    print('  warp #%d |flow| mean %.3f max %.2f' % (k, fa, fm))
print('stats:', {k: round(v, 4) for k, v in m._temporal_stats.items()
                 if k.startswith('flow_res')})
g = np.maximum(y_np(arr(dpath(s, 'vis', t))), y_np(arr(dpath(s, 'ir', t))))
for nm, ten in (('base (pure)', base), ('ours', out)):
    y = y_np(ten[0].permute(1, 2, 0).float().cpu().numpy())
    c, gc = y[y0:y0 + h, x0:x0 + w], g[y0:y0 + h, x0:x0 + w]
    lap = (4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]).var()
    print('%-12s crop PSNR %.3f  lap %.5f' % (nm, 10 * np.log10(1 / ((c - gc) ** 2).mean()), lap))
