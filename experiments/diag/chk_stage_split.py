import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '.')
from demo_fusion import load_model
from eval_tau import arr, maxy_y, metrics, path as dpath, y_np
to_t = T.ToTensor()
m = load_model('save/run_scratch_fresfused/epoch_5.pth',
               'configs/train/train-m3svd-tri-hyp035-e30-fresfused.yaml', 'cuda').eval()
s, a0, gap = '1230_1154', 330, 8
a1, tm = a0 + gap, a0 + gap // 2
ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
with torch.inference_mode():
    f01 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))[0]
    m.arm_flow_selfsup()
    out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    base = m._warp_base.float().clamp(0, 1)
    pre = m._pre_refine.float().clamp(0, 1)
g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
mag = (0.5 * f01).norm(dim=1)[0].cpu().numpy()
msk = mag >= np.quantile(mag, 0.75)
for nm, ten in (('base', base), ('pre-refine', pre), ('ours', out)):
    y = y_np(ten[0].permute(1, 2, 0).cpu().numpy())
    r = metrics(y, g, msk)
    print('%-11s PSNR %.3f  motion %.3f  lap %.5f' % (nm, r['psnr'], r['psnr_m'], r['lap']))
print('|d_res| mean %.4f px' % float(m._res_pred.norm(dim=1).mean()))
print('res_head: |res| mean %.4f' % float((pre - base).abs().mean()))
