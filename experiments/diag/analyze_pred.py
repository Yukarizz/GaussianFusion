"""Why is the model 8 dB below naive alpha blending?  Separate the possible
causes: global brightness/contrast bias vs structural misalignment vs blur.

Usage: python analyze_pred.py <checkpoint.pth> [cov_temp] [cra_temp]
"""
import os
import sys
import importlib.util
import torch
import torch.nn.functional as F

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


def psnr(a, b):
    return (-10.0 * torch.log10(((a - b) ** 2).mean() + 1e-8)).item()


model = ovf.build_model().cuda().eval()
model.load_state_dict(torch.load(CKPT, map_location='cpu'), strict=False)

sample = torch.load(os.path.join(ROOT, 'overfit_single/sample.pt'), map_location='cpu')
keys = ['vis_anchor0', 'ir_anchor0', 'vis_anchor1', 'ir_anchor1', 'vis_gt', 'ir_gt']
b = {k: sample[k].unsqueeze(0).cuda() for k in keys}
tau = sample['tau'].cuda()
scale = sample['scale'].unsqueeze(0).cuda()

vis_0, vis_N, vis_gt = b['vis_anchor0'], b['vis_anchor1'], b['vis_gt']
with torch.no_grad():
    pred = model(b['vis_anchor0'], b['ir_anchor0'],
                 b['vis_anchor1'], b['ir_anchor1'], scale=scale, tau=tau)
pred = pred.clamp(0, 1)

tau_f = float(tau.item())
blend = ((1.0 - tau_f) * vis_0 + tau_f * vis_N).clamp(0, 1)

print(f'checkpoint: {CKPT}')
print(f'pred  : mean={pred.mean():.4f} std={pred.std():.4f} min={pred.min():.4f} max={pred.max():.4f}')
print(f'vis_gt: mean={vis_gt.mean():.4f} std={vis_gt.std():.4f} min={vis_gt.min():.4f} max={vis_gt.max():.4f}')
print(f'blend : mean={blend.mean():.4f} std={blend.std():.4f}')
print()
print(f'PSNR pred  -> vis_gt : {psnr(pred, vis_gt):.2f} dB')
print(f'PSNR blend -> vis_gt : {psnr(blend, vis_gt):.2f} dB')
print(f'PSNR pred  -> blend  : {psnr(pred, blend):.2f} dB')
print(f'PSNR vis_0 -> vis_gt : {psnr(vis_0, vis_gt):.2f} dB')
print(f'PSNR vis_N -> vis_gt : {psnr(vis_N, vis_gt):.2f} dB')
print()

# --- how much is a global brightness/contrast bias? ---
# least-squares affine fit per channel: pred_hat = a*pred + b
p = pred[0].permute(1, 2, 0).reshape(-1, 3)
g = vis_gt[0].permute(1, 2, 0).reshape(-1, 3)
fit = torch.cat([p, torch.ones_like(p[:, :1])], dim=1)
sol = torch.linalg.lstsq(fit, g).solution          # [3(slope+?), 3]
a = sol[:3].diag() if False else torch.stack([sol[0, 0], sol[1, 1], sol[2, 2]])
bb = sol[3]
corrected = (p * a + bb).clamp(0, 1).view_as(pred[0].permute(1, 2, 0)).permute(2, 0, 1).unsqueeze(0)
print(f'per-channel affine fit: slope={a.tolist()} intercept={bb.tolist()}')
print(f'PSNR after affine fix  : {psnr(corrected, vis_gt):.2f} dB   '
      f'(gain {psnr(corrected, vis_gt) - psnr(pred, vis_gt):+.2f} dB)')
print()

# --- how much is blur? blur the GT to see ceiling ---
for k in [3, 5, 7, 9]:
    gt_blur = F.avg_pool2d(vis_gt, k, stride=1, padding=k // 2)
    print(f'PSNR vis_gt blurred k={k} -> vis_gt : {psnr(gt_blur, vis_gt):.2f} dB')

# --- sharpness comparison: gradient energy ---
gy =(pred[:, :, 1:, :] - pred[:, :, :-1, :]).abs().mean().item()
gx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]).abs().mean().item()
ggy = (vis_gt[:, :, 1:, :] - vis_gt[:, :, :-1, :]).abs().mean().item()
ggx = (vis_gt[:, :, :, 1:] - vis_gt[:, :, :, :-1]).abs().mean().item()
print()
print(f'gradient energy  pred={((gx + gy) / 2):.5f}   vis_gt={((ggx + ggy) / 2):.5f}   '
      f'ratio={((gx + gy) / 2) / ((ggx + ggy) / 2):.3f}')
