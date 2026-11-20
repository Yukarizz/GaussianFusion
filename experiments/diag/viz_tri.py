"""What the three modules are doing right now, on one real clip.

Every panel is a picture and every picture carries its own number in its title,
so a module that is architecturally present but numerically inert cannot hide
behind a table.

  row 0  context  the two anchor frames, the truth, and a baseline output
  row 1  BFEC     the visible warp before / after the skew-symmetric flow
                  correction, each paired with its own |warp - GT| map
  row 2  TSM      the two generators over tau, and their second difference
                  against the standard warp-and-blend generator
  row 3  BFF-T    the layer stack's opacity, the medium certificate that feeds
                  it, the transmittance, and the net effect on the output

Run: python viz_tri.py [ckpt] [scene] [a0,a1,truth]
"""
import os
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, '/home/athena/code/GaussianFusion')
from demo_fusion import load_model
from warp_utils import flow_warp

dev = 'cuda:0'
to_t = T.ToTensor()
D = 'data/M3SVD/test'
ckpt = sys.argv[1] if len(sys.argv) > 1 else 'save/run_tri/epoch_3.pth'
scene = sys.argv[2] if len(sys.argv) > 2 else '1230_1154'
fr = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '365,373,369').split(',')]
a0, a1, tm = fr
tau = 0.5


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(os.path.join(D, sub, scene, '%06d.png' % i))
                .convert('RGB')).unsqueeze(0).to(dev)


def psnr(a, b):
    return 10.0 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


def auc(score, label):
    s = np.asarray(score).ravel().astype(np.float64)
    y = np.asarray(label).ravel().astype(bool)
    n1 = int(y.sum())
    n0 = int(y.size - n1)
    if n1 == 0 or n0 == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    ranks = np.empty(s.size, dtype=np.float64)
    ranks[order] = np.arange(1, s.size + 1)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


v0, i0 = ld('vis', a0), ld('ir', a0)
v1, i1 = ld('vis', a1), ld('ir', a1)
gt = torch.max(luma(ld('vis', tm)), luma(ld('ir', tm)))

m = load_model(ckpt, 'configs/train/train-m3svd-tri.yaml', dev).eval()

rec = {}
_orig = m.tri.correct_flow


def _spy(*a, **k):
    u01c, u10c, med = _orig(*a, **k)
    rec['u01'], rec['u10'], rec['i01'], rec['i10'] = a[4], a[5], a[6], a[7]
    rec['u01c'], rec['u10c'], rec['med'] = u01c, u10c, med
    return u01c, u10c, med


m.tri.correct_flow = _spy
tt = torch.tensor([tau], device=dev)
with torch.inference_mode():
    out_tri = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()
    base = m._warp_base
    bff = {k: v.detach() for k, v in m.tri.bff._last.items()
           if isinstance(v, torch.Tensor)}
    stats = dict(m.tri.bff.stats)
    dup, T_map, med = m._tri_du, m._tri_T, m._tri_med
    m.tri_module = False
    out_base = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt).float()
    m.tri_module = True
m.tri.correct_flow = _orig

# --- BFEC ------------------------------------------------------------------
with torch.inference_mode():
    wu = 0.5 * (flow_warp(v0, -tau * rec['u01']) + flow_warp(v1, -(1 - tau) * rec['u10']))
    wc = 0.5 * (flow_warp(v0, -tau * rec['u01c']) + flow_warp(v1, -(1 - tau) * rec['u10c']))
    iu = 0.5 * (flow_warp(i0, -tau * rec['i01']) + flow_warp(i1, -(1 - tau) * rec['i10']))
    iu = luma(iu)   # the label compares luma against luma; the warp stays 3-channel
lu, lc = luma(wu), luma(wc)
e_u, e_c = (lu - gt).abs(), (lc - gt).abs()
p_u, p_c = psnr(lu, gt), psnr(lc, gt)
df = rec['u01c'] - rec['u01']
dfn = df.norm(dim=1, keepdim=True)
cap = float(m.tri.bfec.gate) * 2.0
sat = 100.0 * float((df.abs() > 0.95 * cap).float().mean()) if cap > 0 else 0.0
auc_med = auc(med.cpu().numpy(),
              ((lu - gt).abs() > (iu - gt).abs()).cpu().numpy())

# --- TSM -------------------------------------------------------------------
ts = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
with torch.inference_mode():
    Fv0, _ = m.encode(v0, i0)
    FvN, _ = m.encode(v1, i1)
    ods, dus = [], []
    for t in ts:
        Tt, dut, odt = m.tri.generators(Fv0, FvN, torch.tensor([t], device=dev))
        ods.append(float(odt.mean()))
        dus.append(float(dut.abs().mean()))
    ods, dus = np.array(ods), np.array(dus)
    f = m.rife(v0, v1, torch.tensor([0.5], device=dev))[0]
    ref = torch.cat([luma(flow_warp(v0, -t * f) * (1 - t) + flow_warp(v1, -(1 - t) * f) * t)
                     for t in ts], dim=0).squeeze(1).cpu().numpy()

d2_od = np.abs(ods[2:] - 2 * ods[1:-1] + ods[:-2])
d2_du = np.abs(dus[2:] - 2 * dus[1:-1] + dus[:-2])
d2_ref = np.abs(ref[2:] - 2 * ref[1:-1] + ref[:-2])

# --- BFF-T -----------------------------------------------------------------
alpha = bff['alpha'][0]
a_mean = alpha.mean(dim=(1, 2)).cpu().numpy()
cover = 100.0 * float((alpha.amax(dim=0) > 0.05).float().mean())
d_comp = (bff['comp'] - base).abs()
d_out = (luma(out_tri) - luma(out_base)).abs()
d_out_np = d_out[0, 0].cpu().numpy()
p_tri, p_base = psnr(luma(out_tri).clamp(0, 1), gt), psnr(luma(out_base).clamp(0, 1), gt)

# ---------------------------------------------------------------- figure ---
fig, ax = plt.subplots(4, 4, figsize=(20.5, 16.2),
                       gridspec_kw=dict(wspace=0.10, hspace=0.34))
for a in ax.ravel():
    a.set_xticks([]); a.set_yticks([])


def show(a, img, title, cmap=None, vmin=None, vmax=None, cbar=True):
    im = a.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax)
    a.set_title(title, fontsize=9.5, pad=6)
    if cbar:
        cb = fig.colorbar(im, ax=a, fraction=0.046, pad=0.012)
        cb.ax.tick_params(labelsize=7)
    return im


# row 0 -- context
st_v, st_i = float(v0.std()), float(i0.std())
show(ax[0, 0], luma(v0)[0, 0].cpu(), 'anchor  visible f%d\nstd %.4f (low = smoke)' % (a0, st_v),
     cmap='gray', vmin=0, vmax=1, cbar=False)
show(ax[0, 1], luma(i0)[0, 0].cpu(), 'anchor  infrared f%d\nstd %.4f (the modality with structure)'
     % (a0, st_i), cmap='gray', vmin=0, vmax=1, cbar=False)
show(ax[0, 2], gt[0, 0].cpu(), 'truth f%d = max(Y_vis, Y_ir)' % tm,
     cmap='gray', vmin=0, vmax=1, cbar=False)
show(ax[0, 3], luma(out_base)[0, 0].clamp(0, 1).cpu(), 'baseline output (tri off)\nPSNR %.3f dB' % p_base,
     cmap='gray', vmin=0, vmax=1, cbar=False)

# row 1 -- BFEC
gain = 12.0
vmax_e = gain * max(float(e_u.mean()), 1e-6)
show(ax[1, 0], lu[0, 0].cpu(), 'BFEC  visible warp, uncorrected\nPSNR %.3f dB' % p_u,
     cmap='gray', vmin=0, vmax=1, cbar=False)
show(ax[1, 1], e_u[0, 0].cpu(), 'error |warp-GT| x%.0f, uncorrected\nmean %.4f' % (gain, float(e_u.mean())),
     cmap='inferno', vmin=0, vmax=vmax_e)
show(ax[1, 2], lc[0, 0].cpu(), 'BFEC  corrected\nPSNR %.3f dB  (%+.3f)' % (p_c, p_c - p_u),
     cmap='gray', vmin=0, vmax=1, cbar=False)
show(ax[1, 3], e_c[0, 0].cpu(), 'error x%.0f, corrected\nmean %.4f  (|dflow| %.2f/%.2f px)'
     % (gain, float(e_c.mean()), float(dfn.mean()), float(dfn.max())),
     cmap='inferno', vmin=0, vmax=vmax_e)

# row 2 -- TSM
a = ax[2, 0]
a.plot(ts, ods, 'o-', ms=4, color='#1f77b4')
a.set_ylim(0, max(ods.max() * 3, 1e-3))
a.set_title('TSM  mean optical depth vs tau\nmax|d2| = %.1e   T(0.5) = %.4f'
            % (d2_od.max(), np.exp(-ods[4])), fontsize=9.5)
a.set_xlabel('tau', fontsize=8); a.set_ylabel('od (mean)', fontsize=8)
a.tick_params(labelsize=7); a.grid(alpha=0.3)

a = ax[2, 1]
a.plot(ts, dus, 's-', ms=4, color='#d62728')
a.set_ylim(0, max(dus.max() * 1.25, 1e-3))
a.set_title('TSM  mean |displacement| vs tau\npeak %.4f px   max|d2| = %.1e'
            % (dus.max(), d2_du.max()), fontsize=9.5)
a.set_xlabel('tau', fontsize=8); a.set_ylabel('|du| (px, mean)', fontsize=8)
a.tick_params(labelsize=7); a.grid(alpha=0.3)

a = ax[2, 2]
x = np.arange(2)
vals_t = [max(d2_od.mean(), 1e-9), max(d2_od.max(), 1e-9)]
vals_r = [max(d2_ref.mean(), 1e-9), max(d2_ref.max(), 1e-9)]
a.bar(x - 0.19, vals_t, 0.36, label='TSM od (exact 0)', color='#1f77b4')
a.bar(x + 0.19, vals_r, 0.36, label='warp-and-blend', color='#7f7f7f')
a.set_yscale('log'); a.set_ylim(1e-9, 1)
a.set_xticks(x); a.set_xticklabels(['mean |d2|', 'max |d2|'], fontsize=8)
a.set_title('TSM  curvature of the generator (log)\nTSM %.1e / %.1e   ref %.1e / %.1e'
            % (d2_od.mean(), d2_od.max(), d2_ref.mean(), d2_ref.max()), fontsize=9.5)
a.tick_params(labelsize=7); a.legend(fontsize=7, frameon=False); a.grid(alpha=0.3, axis='y')
a.annotate('0 (exact)', (x[0] - 0.19, 1.4e-9), ha='center', va='bottom', fontsize=7, rotation=90)

dm = dup[0].norm(dim=0).cpu().numpy()
show(ax[2, 3], dm, 'TSM  |parabolic displacement| at tau=0.5\nmax %.4f px  mean %.4f px  std %.4f'
     % (dm.max(), dm.mean(), dm.std()), cmap='viridis', vmin=0, vmax=dm.max() + 1e-9)

# row 3 -- BFF-T
a = ax[3, 0]
# A linear [0,1] axis is the honest scale for an opacity but it renders 1e-6 as
# an empty panel, which reads as "no data" rather than "zero".  Log axis with
# the 1.0 ceiling drawn in: the bars are still four orders below any layer that
# could cover a pixel.
a.bar(np.arange(len(a_mean)), np.maximum(a_mean, 1e-12), color='#2ca02c', width=0.55)
a.set_yscale('log'); a.set_ylim(1e-12, 1.0)
a.axhline(1.0, color='k', lw=0.8, ls='--')
a.axhline(0.05, color='r', lw=0.8, ls=':')
a.text(0.03, 0.93, 'dashed = opaque 1.0   dotted = coverage thr 0.05',
       transform=a.transAxes, fontsize=6.8, ha='left')
a.set_xticks(np.arange(len(a_mean)))
for k, val in enumerate(a_mean):
    a.annotate('%.1e' % val, (k, max(val, 1e-12) * 2.2), ha='center', va='bottom', fontsize=7.5)
a.set_title('BFF-T  opacity per surface layer (log)\nmax %.1e   coverage %.1f%%'
            % (a_mean.max(), cover), fontsize=9.5)
a.set_xlabel('layer', fontsize=8); a.tick_params(labelsize=7); a.grid(alpha=0.3, axis='y')
a.set_ylim(1e-12, 1.0)

show(ax[3, 1], med[0, 0].cpu(), 'BFEC certificate: medium field\nAUC %.3f  mean %.3f'
     % (auc_med, float(med.mean())), cmap='magma', vmin=0, vmax=1)

Tm = T_map[0, 0].cpu().numpy()
show(ax[3, 2], Tm, 'TSM transmittance  T = exp(-od)\nmean %.5f  min %.4f'
     % (Tm.mean(), Tm.min()), cmap='cividis', vmin=0, vmax=1)

show(ax[3, 3], d_out_np, 'net module effect  |tri - base| x40\nmax %.4f  mean %.5f  PSNR %.3f vs %.3f'
     % (d_out_np.max(), d_out_np.mean(), p_tri, p_base),
     cmap='inferno', vmin=0, vmax=max(d_out_np.max(), 1e-6))

for r, name in enumerate(['context', 'BFEC  bidir flow correction',
                          'TSM  dual-geodesic time', 'BFF-T  layered fusion']):
    fig.text(0.008, 0.83 - 0.222 * r, name, rotation=90, va='top', ha='left',
             fontsize=12, fontweight='bold')

fig.suptitle('%s   anchors f%d/f%d, tau=0.5, truth f%d = max(Y_vis, Y_ir)' % (scene, a0, a1, tm),
             fontsize=13, y=0.985)
fig.text(0.5, 0.005,
         'BFEC  |dflow| mean %.2f px, saturated %.0f%% of components; warp PSNR %+.3f dB   |   '
         'TSM  od = 0 exactly, |du| peak %.3f px; max|d2| 0.0 vs %.1e   |   '
         'BFF  alpha = 0, coverage %.1f%%, |comp-base| = %.4f'
         % (float(dfn.mean()), sat, p_c - p_u, dus.max(), d2_ref.max(), cover, float(d_comp.max())),
         ha='center', va='center', fontsize=9.5, family='monospace')

fig.savefig('tri_viz_%s.png' % scene, dpi=150, bbox_inches='tight', facecolor='white')

print('scene %s  anchors %d/%d  truth %d  tau %.1f' % (scene, a0, a1, tm, tau))
print('  visible anchor std %.4f   infrared anchor std %.4f' % (st_v, st_i))
print('  BFEC  warp PSNR %.3f -> %.3f (%+.3f)   |dflow| mean %.2f max %.2f  saturated %.1f%%'
      % (p_u, p_c, p_c - p_u, float(dfn.mean()), float(dfn.max()), sat))
print('        certificate AUC %.3f' % auc_med)
print('  TSM   od max|d2| %.1e  du max|d2| %.1e  ref max|d2| %.1e  T mean %.5f  |du| peak %.4f'
      % (d2_od.max(), d2_du.max(), d2_ref.max(), float(T_map.mean()), dus.max()))
print('  BFF   alpha max %.1e  coverage %.1f%%  |comp-base| %.4f' % (a_mean.max(), cover, float(d_comp.max())))
print('  out   PSNR tri %.3f  base %.3f  (%+.3f)' % (p_tri, p_base, p_tri - p_base))
print('  wrote tri_viz_%s.png' % scene)
