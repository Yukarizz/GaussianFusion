"""Is the colour head saturated?  colour = sigmoid(logits - 2.0); if |logits-2|
is large the sigmoid derivative vanishes and the head can never learn.

Usage: python diag_color_sat.py <checkpoint.pth> [cov_temp] [cra_temp]
"""
import os
import sys
import importlib.util
import torch

CKPT = sys.argv[1] if len(sys.argv) > 1 else 'ovf2_A_base/model_overfit.pth'
COV = sys.argv[2] if len(sys.argv) > 2 else '0'
CRA = sys.argv[3] if len(sys.argv) > 3 else '0'

os.environ['CUDA_VISIBLE_DEVICES'] = '2'
os.environ['OVERFIT_COV_TEMP'] = COV
os.environ['OVERFIT_CRA_TEMP'] = CRA
os.environ['OVERFIT_OFFSET_MAX'] = '16'
os.environ['OVERFIT_DENSE'] = 'none'

ROOT = '/home/zeyang/code/GaussianFusion'
sys.path.insert(0, ROOT)
os.chdir(ROOT)

spec = importlib.util.spec_from_file_location('ovf', os.path.join(ROOT, 'overfit_single.py'))
ovf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ovf)

model = ovf.build_model().cuda().eval()
model.load_state_dict(torch.load(CKPT, map_location='cpu'), strict=False)

CAP = {}
_orig_cc = model.conv_color


def cc(x):
    o = _orig_cc(x)
    if 'logits' not in CAP:
        CAP['logits'] = o.detach().float().cpu()
    return o


object.__setattr__(model, 'conv_color', cc)   # bypass nn.Module attr check

sample = torch.load(os.path.join(ROOT, 'overfit_single/sample.pt'), map_location='cpu')
keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
b = {k: sample[k].unsqueeze(0).cuda() for k in keys}
tau = sample['tau'].cuda()
scale = sample['scale'].unsqueeze(0).cuda()

with torch.no_grad():
    model(b['vis_anchor0'], b['ir_anchor0'],
          b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)

lg = CAP['logits']
print(f'conv_color logits: mean={lg.mean():.4f} std={lg.std():.4f} '
      f'min={lg.min():.4f} max={lg.max():.4f}')

s = torch.sigmoid(lg - 2.0)
print(f'after sigmoid(x-2): mean={s.mean():.4f} std={s.std():.4f} '
      f'min={s.min():.4f} max={s.max():.4f}')

# sigmoid derivative: s*(1-s); saturated when < 0.05
deriv = s * (1 - s)
sat = (deriv < 0.05).float().mean().item()
print(f'sigmoid derivative: mean={deriv.mean():.4f} | saturated(<0.05) frac={sat:.2%}')

for thr in (2.0, 3.0, 4.0):
    frac = ((lg - 2.0).abs() > thr).float().mean().item()
    print(f'  |logits-2| > {thr}: {frac:.2%}')
