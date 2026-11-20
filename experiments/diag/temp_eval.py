"""Temporal-consistency evaluation for the two stabilising modules.

Why this exists: TSM and BFF-T are not supposed to change single-frame quality.
Scoring them by PSNR at tau = 0.5 asks a question they were not built to answer,
and the answer comes back "no change", which reads as "no effect" but is not.
What they claim is a property of the tau AXIS: the frame sequence must be a
smooth function of tau, not seven independent guesses.

The dataset is a real video, so every intermediate frame exists.  Between two
anchors 8 frames apart there are 7 true frames, which means consistency can be
measured against the truth rather than against itself:

  PSNR(tau)      accuracy at each tau, and its spread over tau -- a method that
                 is only good at tau = 0.5 has a wide spread
  E_tc(tau)      temporal warp error: warp the prediction at tau_k onto tau_k+1
                 with a FIXED flow estimator and compare to the prediction there.
                 Low means adjacent predictions agree about the motion.
                 Reported next to PSNR because a frozen image scores perfectly
                 on E_tc while being useless, so neither number stands alone.
  D2(tau)        |I(k-1) - 2I(k) + I(k+1)| at fixed pixels, along tau.  Model
                 free, no flow involved: it is the curvature of the intensity
                 profile in time, i.e. flicker.
  sigma_PSNR     std of PSNR over tau.  A stabilised model should not have a
                 tau it is bad at.

Run: python temp_eval.py [ckpt] [scenes] [--gap 8]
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
SCENES = [(s.split(':')[0], int(s.split(':')[1])) for s in
          (sys.argv[2] if len(sys.argv) > 2 else
           '1230_1154:365,0111_1716:56,0117_1620:296').split(',')]
GAP = int(sys.argv[3]) if len(sys.argv) > 3 else 8


def luma(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def ld(mod, i):
    sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
    return to_t(Image.open(os.path.join(D, sub, s, '%06d.png' % i))
                .convert('RGB')).unsqueeze(0).to(dev)


def psnr(a, b):
    return 10.0 * np.log10(1.0 / max(float(((a - b) ** 2).mean()), 1e-12))


CFG = os.environ.get('CFG', 'configs/train/train-m3svd-tri.yaml')
m = load_model(ckpt, CFG, dev).eval()
taus = [k / GAP for k in range(1, GAP)]
print('ckpt %s   gap %d   tau grid %s' % (ckpt, GAP, np.round(taus, 3)))

rows = []
per_scene = {}

for s, a0 in SCENES:
    a1 = a0 + GAP
    v0, i0 = ld('vis', a0), ld('ir', a0)
    v1, i1 = ld('vis', a1), ld('ir', a1)
    gts = [torch.max(luma(ld('vis', a0 + k)), luma(ld('ir', a0 + k))) for k in range(GAP + 1)]

    seqs = {}
    for name in ('naive', 'base', 'tri'):
        seq = [luma(v0)]
        with torch.inference_mode():
            for t in taus:
                tt = torch.tensor([t], device=dev)
                if name == 'naive':
                    f = m.rife(v0, v1, tt)[0]
                    img = flow_warp(v0, -t * f) * (1 - t) + flow_warp(v1, -(1 - t) * f) * t
                else:
                    m.tri_module = (name == 'tri')
                    img = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=tt)
                    m.tri_module = True
                seq.append(luma(img).clamp(0, 1))
            seq.append(luma(v1))
        seqs[name] = seq

    # ---- metrics -----------------------------------------------------------
    stat = {}
    for name, seq in seqs.items():
        p = [psnr(seq[k], gts[k]) for k in range(1, GAP)]
        d2 = [float((seq[k - 1] - 2 * seq[k] + seq[k + 1]).abs().mean()) for k in range(1, GAP)]
        et = []
        with torch.inference_mode():
            for k in range(GAP):
                rgb_a = torch.cat([seq[k]] * 3, dim=1)
                rgb_b = torch.cat([seq[k + 1]] * 3, dim=1)
                f = m.rife(rgb_a, rgb_b, torch.tensor([0.5], device=dev))[0]
                et.append(float((flow_warp(seq[k], -f) - seq[k + 1]).abs().mean()))
        stat[name] = dict(psnr=p, d2=d2, etc=et)
    per_scene[s] = dict(seqs=seqs, gts=gts, stat=stat, a0=a0, a1=a1)

    print('\n--- %s  anchors %d/%d' % (s, a0, a1))
    print('  %-6s %7s %7s %8s %9s %8s' % ('', 'PSNR', 'sig', 'E_tc', 'D2', 'worstD2'))
    for name in ('naive', 'base', 'tri'):
        st = stat[name]
        print('  %-6s %7.3f %7.3f %8.4f %9.5f %8.5f'
              % (name, np.mean(st['psnr']), np.std(st['psnr']),
                 np.mean(st['etc']), np.mean(st['d2']), np.max(st['d2'])))
        rows.append((s, name, np.mean(st['psnr']), np.std(st['psnr']),
                     np.mean(st['etc']), np.mean(st['d2'])))

print('\n=== mean over %d clips ===' % len(SCENES))
print('  %-6s %7s %7s %8s %9s' % ('', 'PSNR', 'sig', 'E_tc', 'D2'))
for name in ('naive', 'base', 'tri'):
    r = [x for x in rows if x[1] == name]
    print('  %-6s %7.3f %7.3f %8.4f %9.5f'
          % (name, np.mean([x[2] for x in r]), np.mean([x[3] for x in r]),
             np.mean([x[4] for x in r]), np.mean([x[5] for x in r])))

# ---- control: is D2 removable at no cost? --------------------------------
# A stabilising module is only meaningful if the flicker it removes is not the
# flicker that carries the image content.  Post-hoc smoothing of the tau
# sequence is the cheapest possible stabiliser, so it gives the frontier every
# learned stabiliser has to beat: how much D2 can come out, and what PSNR pays.
ALPHAS = [0.0, 0.25, 0.5, 0.75]
sweep = {a: [] for a in ALPHAS}      # (psnr, d2) per scene, for the tri sequence
for s, a0 in SCENES:
    d = per_scene[s]
    seq, gts = d['seqs']['tri'], d['gts']
    for a in ALPHAS:
        sm = [seq[0]]
        for k in range(1, GAP):
            sm.append((seq[k] + a * (seq[k - 1] - 2 * seq[k] + seq[k + 1])).clamp(0, 1))
        sm.append(seq[GAP])
        p = np.mean([psnr(sm[k], gts[k]) for k in range(1, GAP)])
        d2 = np.mean([float((sm[k - 1] - 2 * sm[k] + sm[k + 1]).abs().mean())
                      for k in range(1, GAP)])
        sweep[a].append((p, d2))

print('\n--- post-hoc tau smoothing of the tri sequence (control) ---')
print('  alpha   PSNR    D2        PSNR cost vs alpha=0')
for a in ALPHAS:
    pm = np.mean([x[0] for x in sweep[a]])
    dm = np.mean([x[1] for x in sweep[a]])
    print('  %.2f    %6.3f  %.5f   %+.3f' % (a, pm, dm, pm - np.mean([x[0] for x in sweep[0]])))

# ------------------------------------------------------------------ figures --
NAMES = ['naive', 'base', 'tri']
COL = {'naive': '#7f7f7f', 'base': '#1f77b4', 'tri': '#d62728'}

for s, a0 in SCENES:
    d = per_scene[s]
    seqs, gts, stat = d['seqs'], d['gts'], d['stat']
    # the row to slice: where the truth actually moves in time
    g = torch.cat([x for x in gts], dim=0)
    tv = g.std(dim=0)[0]                       # [H,W] temporal std of the truth
    y = int(tv.max(dim=0).values.argmax())

    fig, ax = plt.subplots(2, 4, figsize=(21, 9.2),
                           gridspec_kw=dict(wspace=0.12, hspace=0.42))

    # row 0 -- space-time slices at row y
    slices = [('truth', torch.cat(gts, dim=0)), ] + \
             [(n, torch.cat(seqs[n], dim=0)) for n in NAMES]
    for c, (nm, im) in enumerate(slices):
        arr = im[:, 0, y, :].cpu().numpy()
        a = ax[0, c]
        imm = a.imshow(arr, aspect='auto', cmap='gray', vmin=0, vmax=1)
        d2s = np.abs(arr[2:] - 2 * arr[1:-1] + arr[:-2]).mean()
        a.set_title('%s  x-t slice, row %d\n|d2| along tau, THIS row only: %.5f'
                    % (nm, y, d2s), fontsize=9.5)
        a.set_xlabel('x', fontsize=8); a.set_ylabel('tau (0 top -> 1 bottom)', fontsize=8)
        a.tick_params(labelsize=7)
        if c == 0:
            fig.colorbar(imm, ax=a, fraction=0.046, pad=0.012).ax.tick_params(labelsize=7)

    # row 1 -- curves
    a = ax[1, 0]
    xs = np.array(taus)
    for n in NAMES:
        a.plot(xs, stat[n]['psnr'], 'o-', ms=3.5, color=COL[n],
               label='%s  mean %.2f' % (n, np.mean(stat[n]['psnr'])))
    a.set_title('PSNR at every tau (truth = the real frame)\n'
                'spread sigma: naive %.3f  base %.3f  tri %.3f'
                % (np.std(stat['naive']['psnr']), np.std(stat['base']['psnr']),
                   np.std(stat['tri']['psnr'])), fontsize=9.5)
    a.set_xlabel('tau', fontsize=8); a.set_ylabel('PSNR (dB)', fontsize=8)
    a.legend(fontsize=6.5, frameon=False, loc='center left')
    a.tick_params(labelsize=7); a.grid(alpha=0.3)

    a = ax[1, 1]
    xk = np.arange(GAP) / GAP          # E_tc[k] is the step from tau=k/GAP on
    for n in NAMES:
        a.plot(xk, stat[n]['etc'], 'o-', ms=3.5, color=COL[n],
               label='%s  mean %.4f' % (n, np.mean(stat[n]['etc'])))
    a.set_title('temporal warp error between adjacent tau\n'
                '(low alone is meaningless: a frozen frame scores 0)', fontsize=9.5)
    a.set_xlabel('tau', fontsize=8); a.set_ylabel(r'$|W(I_k)-I_{k+1}|$', fontsize=8)
    a.legend(fontsize=7, frameon=False, loc='upper center')
    a.tick_params(labelsize=7); a.grid(alpha=0.3)

    a = ax[1, 2]
    x = np.arange(len(NAMES))
    a.bar(x, [np.mean(stat[n]['d2']) for n in NAMES], 0.55,
          color=[COL[n] for n in NAMES])
    for k, n in enumerate(NAMES):
        a.annotate('%.5f' % np.mean(stat[n]['d2']), (k, np.mean(stat[n]['d2'])),
                   ha='center', va='bottom', fontsize=8)
    a.set_xticks(x); a.set_xticklabels(NAMES, fontsize=8)
    a.set_title('flicker: mean |d2/dtau2| over interior tau\n'
                'flow-free, so it cannot be gamed by a good flow', fontsize=9.5)
    a.tick_params(labelsize=7); a.grid(alpha=0.3, axis='y')

    # panel 4: tau profile at the most temporally unstable pixel of the truth
    a = ax[1, 3]
    yy, xx = np.unravel_index(int(tv.argmax()), tv.shape)
    for nm, im in [('truth', torch.cat(gts, dim=0))] + \
                  [(n, torch.cat(seqs[n], dim=0)) for n in NAMES]:
        a.plot(np.arange(GAP + 1) / GAP, im[:, 0, yy, xx].cpu().numpy(), 'o-', ms=3,
               color='k' if nm == 'truth' else COL[nm], label=nm)
    a.set_title('tau profile at the most unstable pixel (y=%d, x=%d)\n'
                'truth is smooth; the question is who wiggles' % (yy, xx), fontsize=9.5)
    a.set_xlabel('tau', fontsize=8); a.set_ylabel('luma', fontsize=8)
    a.legend(fontsize=7, frameon=False)
    a.tick_params(labelsize=7); a.grid(alpha=0.3)

    fig.suptitle('%s   anchors %d/%d, %d true intermediate frames, tau grid 1/%d'
                 % (s, a0, a0 + GAP, GAP - 1, GAP), fontsize=13, y=0.97)
    fig.savefig('temp_%s.png' % s, dpi=150, bbox_inches='tight', facecolor='white')
    print('wrote temp_%s.png' % s)

if len(SCENES) > 1:
    fig, a = plt.subplots(1, 1, figsize=(9.0, 5.8))

    def clip_stat(n):
        pm = np.mean([[psnr(per_scene[s]['seqs'][n][k], per_scene[s]['gts'][k])
                       for k in range(1, GAP)] for s, _ in SCENES])
        dm = np.mean([[float((per_scene[s]['seqs'][n][k - 1] - 2 * per_scene[s]['seqs'][n][k]
                              + per_scene[s]['seqs'][n][k + 1]).abs().mean())
                       for k in range(1, GAP)] for s, _ in SCENES])
        return dm, pm

    xn, yn = clip_stat('naive')
    xb, yb = clip_stat('base')
    xt, yt = clip_stat('tri')
    a.plot(xn, yn, 'o', ms=11, color=COL['naive'])
    a.annotate('naive warp-blend\n%.2f dB, D2 %.4f' % (yn, xn), (xn, yn),
               textcoords='offset points', xytext=(12, 6), fontsize=8.5, color='#555555')
    # base and tri are the same point to three decimals; drawing them apart would
    # be a lie, so draw one and say so
    a.plot(xt, yt, 'o', ms=13, color=COL['tri'])
    a.plot(xb, yb, 'o', ms=6, mfc='none', mec=COL['base'], mew=1.6)
    a.annotate('base %.2f dB / tri %.2f dB\nD2 %.4f / %.4f  (same point)'
               % (yb, yt, xb, xt), (xt, yt), textcoords='offset points',
               xytext=(12, -44), fontsize=8.5,
               arrowprops=dict(arrowstyle='-', lw=0.8, color='k'))

    xs = [np.mean([x[1] for x in sweep[A]]) for A in ALPHAS]
    ys = [np.mean([x[0] for x in sweep[A]]) for A in ALPHAS]
    a.plot(xs, ys, 'k--o', ms=6, lw=1.2, label='post-hoc tau smoothing of the tri sequence')
    offs = [(8, 10), (10, 6), (-6, 12), (-46, -16)]
    for A, x_, y_, off in zip(ALPHAS, xs, ys, offs):
        a.annotate('alpha %.2f' % A, (x_, y_), textcoords='offset points',
                   xytext=off, fontsize=7.5, color='k')
    a.set_xlabel('flicker   mean |d2I/dtau2| over interior tau   (lower is better)', fontsize=9)
    a.set_ylabel('accuracy   mean PSNR over all tau (dB, higher is better)', fontsize=9)
    a.set_xlim(0.008, 0.034); a.set_ylim(18.8, 29.8)
    a.set_title('accuracy vs temporal flicker, %d clips, %d interior tau each\n'
                'only the dashed curve buys stability; the model does not use it yet'
                % (len(SCENES), GAP - 1), fontsize=10)
    a.grid(alpha=0.3); a.legend(fontsize=8, frameon=False, loc='lower right')
    fig.tight_layout()
    fig.savefig('temp_frontier.png', dpi=150, facecolor='white')
    print('wrote temp_frontier.png')
