"""Blur or ghost?  A blur leaves a smooth halo in the difference; a ghost leaves
a second stroke.  Save mx | base | diff for the text crop, magnified."""
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, '.')
from demo_fusion import load_model
from eval_tau import path as dpath, y_np
from models.gaussian_fusion import flow_warp

to_t = T.ToTensor()
m = load_model('save/run_scratch_hyp035/epoch_30.pth',
               'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()
s, t, gap = '1230_1154', 334, 8
a0, a1 = t - gap // 2, t + gap // 2
ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
tt = torch.full((1, 1, 1, 1), 0.5, device='cuda')
y0, x0, h, w = 292, 125, 62, 178
cap = {}
orig = m._maxy_fuse
m._maxy_fuse = lambda v, i: (cap.setdefault('p', (v.detach().clone(), i.detach().clone())), orig(v, i))[1]

with torch.inference_mode():
    f01, f10 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
    m.arm_flow_selfsup()
    m.tri_module = False
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    base = y_np(m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    m.tri_module = True
    m.arm_flow_selfsup()
    out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    base_tri = y_np(m._warp_base.float()[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
    ours = y_np(out[0].permute(1, 2, 0).float().cpu().numpy())

mv = y_np(cap['p'][0][0].permute(1, 2, 0).float().cpu().numpy())   # model's own vis warp
mi = y_np(cap['p'][1][0].permute(1, 2, 0).float().cpu().numpy())
mx_model = np.maximum(mv, mi)
g = np.maximum(y_np(np.asarray(Image.open(dpath(s, 'vis', t)).convert('RGB')) / 255.0),
               y_np(np.asarray(Image.open(dpath(s, 'ir', t)).convert('RGB')) / 255.0))

cr = lambda a: a[y0:y0 + h, x0:x0 + w]
pan = [('GT', cr(g)), ("max'Y' of the pair\n(model's own warps)", cr(mx_model)),
       ('base, BFF-T off', cr(base)), ('ours', cr(ours))]
fig, axs = plt.subplots(2, 4, figsize=(11.0, 4.3),
                        gridspec_kw=dict(height_ratios=[1.5, 1]))
for j, (nm, im) in enumerate(pan):
    axs[0, j].imshow(im, cmap='gray', vmin=0, vmax=1, interpolation='lanczos')
    axs[0, j].set_title(nm, fontsize=8)
    axs[0, j].set_xticks([]); axs[0, j].set_yticks([])
for j, nm in enumerate(['maxY', 'base, BFF-T off', 'ours', 'base (BFF-T on)']):
    src = {'maxY': cr(mx_model), 'base, BFF-T off': cr(base),
           'ours': cr(ours), 'base (BFF-T on)': cr(base_tri)}[nm]
    d = src - cr(g)
    axs[1, j].imshow(d, cmap='RdBu_r', vmin=-0.2, vmax=0.2, interpolation='lanczos')
    axs[1, j].set_title('diff vs GT: %s' % nm, fontsize=7)
    axs[1, j].set_xticks([]); axs[1, j].set_yticks([])
fig.tight_layout(pad=0.3)
fig.savefig('results_viz/paper/diff_ghost.png', dpi=280)
print('wrote results_viz/paper/diff_ghost.png')
print('mean|maxY-GT| %.4f  mean|base-GT| %.4f  mean|ours-GT| %.4f'
      % (np.abs(cr(mx_model) - cr(g)).mean(), np.abs(cr(base) - cr(g)).mean(),
         np.abs(cr(ours) - cr(g)).mean()))
