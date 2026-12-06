"""Layout experiment for the qualitative figure -- NOT yet wired into the paper.

Horizontal structure asked for:

    | Vis. anchors | IR anchors | GT (V / IR) | CDDFuse | EMMA | DCEvo | UniVF | floor | ours |

  * one panel per modality for the inputs: the two anchors t-4 / t+4 are
    *blended* into a single frame, so the input pair costs one column instead
    of two, and the ghosting in the panel is itself the evidence that the gap
    is large.
  * GT is a single panel: visible reference in the top-left half, infrared
    reference in the bottom-right half (anti-diagonal split), with the motion
    region -- the same top-10% of |tau*f01| the per-panel number is averaged
    over -- tinted and outlined on it, so the number is never disembodied.
  * everything from column four on is unchanged from viz_qual_all.py: same
    frames, same chronology, same shared chroma, same oracle affine
    recalibration, motion-region PSNR inside each panel bottom-right.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/viz_qual_layout.py
"""
import argparse
import os

GTZOOM = 'target'
MO = 'mark'
REG_FIRST_ONLY = False
QTOP = 0.30
SMOOTH = 4.0
DEGLOBAL = False
ORDER = 'aligned'
BUS = (102, (330, 320, 135, 180))
MO_K = 0.40
import pickle
import sys

sys.path.insert(0, '.')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle

from baselines_m3svd import build
from demo_fusion import load_model
from eval_tau import arr, maxy_y, path as dpath, psnr, y_np
from models.gaussian_fusion import flow_warp
from univf_m3svd import UniVF, luma
from viz_qual_all import CASES, colour, lsq

to_t = T.ToTensor()

COLS = ['Vis', 'IR', 'GT', 'CDDFuse', 'EMMA', 'DCEvo', 'UniVF', 'floor', 'ours']
HEADS = [('Vis. anchors', '$t\\!-\\!4,\\ t\\!+\\!4$'),
         ('IR anchors', '$t\\!-\\!4,\\ t\\!+\\!4$'),
         ('GT', '$V$ / $IR$'),
         ('CDDFuse', ''), ('EMMA', ''), ('DCEvo', ''),
         ('UniVF$^\\dagger$', ''), ('baseline', ''), ('ours', '')]
TINT = (0.10, 0.86, 1.00)
TINT_A = 0.12


# --------------------------------------------------------------------- pieces
def diag(a, b):
    """Top-left half from a, bottom-right half from b (anti-diagonal split)."""
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    keep = (xx / max(w - 1, 1) + yy / max(h - 1, 1)) < 1.0
    out = b.copy()
    out[keep] = a[keep]
    return out


def stretch(a, lo=1.0, hi=99.5, gamma=0.85):
    """Display-only linear stretch.  infrared_Enhance is dark by construction;
    shown raw, both the IR panel and the IR half of GT read as black."""
    a = np.asarray(a, np.float32)
    s0, s1 = np.percentile(a, [lo, hi])
    return np.clip((a - s0) / max(s1 - s0, 1e-6), 0, 1) ** gamma


def clean_mask(msk):
    """The top-10% of |tau f01| is speckled at the threshold; drawn raw, its
    outline is a field of scribbles.  Open/close and drop components below
    0.15% of the frame -- display only, the numbers use the raw mask."""
    from scipy import ndimage as ndi
    m = ndi.binary_opening(msk, np.ones((5, 5), bool))
    m = ndi.binary_closing(m, np.ones((5, 5), bool))
    lab, n = ndi.label(m)
    if n > 1:
        sz = ndi.sum(m, lab, range(1, n + 1))
        keep = np.zeros_like(m)
        for i, s in enumerate(sz, 1):
            if s >= 0.003 * m.size:
                keep |= (lab == i)
        m = keep
    return ndi.binary_fill_holes(m)


def add_motion(ax, msk, outline=True):
    """Tint + smooth outline of the region the numbers are averaged over.
    The enlarged row gets the tint only: there the outline would cut straight
    across the structure the row exists to show."""
    from scipy import ndimage as ndi
    from skimage import measure
    m = clean_mask(msk)
    if TINT_A > 0:
        tint = np.zeros(m.shape + (4,), np.float32)
        tint[..., 0], tint[..., 1], tint[..., 2] = TINT
        tint[..., 3] = TINT_A * m.astype(np.float32)
        ax.imshow(tint, interpolation='nearest')
    if not outline:
        return
    import matplotlib.patheffects as pe
    soft = ndi.gaussian_filter(m.astype(np.float32), 2.0)
    halo = [pe.withStroke(linewidth=1.15, foreground='k', alpha=0.35),
            pe.Normal()]
    for c in measure.find_contours(soft, 0.5):
        ax.plot(c[:, 1], c[:, 0], color='#2ee6ff', lw=0.5,
                solid_capstyle='round', zorder=5, path_effects=halo)


def dim_outside(img, msk, k=0.40):
    """Keep the scored region at full brightness and drop the rest, so the
    region is legible without a coloured overlay that fights the photo."""
    m = clean_mask(msk)
    out = np.asarray(img, np.float32).copy()
    out[~m] *= k
    return out


def tag(ax, txt, fs=4.7):
    ax.text(0.965, 0.05, txt, transform=ax.transAxes, fontsize=fs, color='w',
            ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.2', fc='k', ec='none', alpha=0.55))


def corner(ax, txt, x, y, ha, va, fs=4.4):
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=fs, color='w',
            ha=ha, va=va,
            bbox=dict(boxstyle='round,pad=0.18', fc='k', ec='none', alpha=0.45))


# ------------------------------------------------------------------ data pass
def build_data(args):
    dev = 'cuda'
    m = load_model(args.ckpt, args.cfg, dev).eval()
    m_ep = None
    if args.flow_ckpt:
        m_ep = load_model(args.flow_ckpt, args.flow_cfg, dev).eval()
        print('[ep-flow] loaded %s (%s) for the baselines\' tau pair'
              % (args.flow_ckpt, m_ep.flow_res_apply))
    bl = {n: build(n, dev) for n in args.methods.split(',') if n}
    uv = UniVF(dev)
    rows = []
    cases = list(CASES)
    cases[0] = (cases[0][0], BUS[0], cases[0][2], BUS[1])
    for s, tm, note, cbox in cases:
        a0, a1 = tm - args.gap // 2, tm + args.gap // 2

        def tp(mod, i):
            sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
            return to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).to(dev)

        v0, i0, v1, i1 = tp('vis', a0), tp('ir', a0), tp('vis', a1), tp('ir', a1)
        m.arm_flow_selfsup()
        # `model` order: capture the pair the network actually fuses, so a black
        # box and our own base see bit-for-bit the same input and the only
        # difference left is the fusion rule.  Rebuilding it from the frozen
        # flows is close but not equal -- the internal warps come out softer and
        # roughly a pixel apart, which is where the ghost in our column lives.
        _orig_maxy = m._maxy_fuse
        _cap = {}
        # Take the LAST call: with flow_on_fused the first max-Y call builds the
        # fused endpoint images for RIFE, and the pair the network actually
        # fuses into the base is the later one.
        m._maxy_fuse = lambda v, i: (
            _cap.__setitem__('p', (v.detach().clone(), i.detach().clone())),
            _orig_maxy(v, i))[1]
        with torch.inference_mode():
            out = m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
        m._maxy_fuse = _orig_maxy
        with torch.inference_mode():
            floor = m._warp_base.float().clamp(0, 1)
            t1 = torch.full((1,), 0.5, device=dev)
            tt = torch.full((1, 1, 1, 1), 0.5, device=dev, dtype=v0.dtype)
            f01, f10, im = m.rife(v0, v1, t1, return_image=True)
            if01, if10 = m.rife(i0, i1, t1)
            wa0 = y_np(flow_warp(v0, -tt * f01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            wa1 = y_np(flow_warp(v1, -((1 - tt) * f10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            ia0 = y_np(flow_warp(i0, -tt * if01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            ia1 = y_np(flow_warp(i1, -((1 - tt) * if10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
            pair_t = (0.5 * (wa0 + wa1), 0.5 * (ia0 + ia1))
            # Endpoint displacement of OUR model, residual included:
            #   d0 = -(tau*f01 + r0),   dN = -((1-tau)*f10 + rN)
            # This is exactly what model.forward applies at its two ends.
            ep_d0 = ep_dn = None
            if m_ep is not None:
                m_ep.arm_flow_selfsup()
                m_ep(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
                _c = m_ep._flow_cache
                if _c is None or _c[2] is None:
                    raise RuntimeError('no flow cache from %s' % args.flow_ckpt)
                _f01, _f10, _fr = _c[0], _c[1], _c[2].float()
                ep_d0 = -((tt * _f01 + _fr[:, 0:2]).to(v0.dtype))
                ep_dn = -(((1 - tt) * _f10 + _fr[:, 2:4]).to(v0.dtype))
                print('  ep-flow  |d0| %.2f  |dN| %.2f px  |r0-rN| p90 %.2f'
                      % (ep_d0.abs().mean().item(), ep_dn.abs().mean().item(),
                         (_fr[:, 0:2] - _fr[:, 2:4]).abs().flatten()
                         .quantile(0.9).item()))
            # "anchor average" pair: each modality is carried to tau by its own
            # SpyNet flow and the two warps are 50/50 averaged, then fused.  This
            # is the construction that puts a ghost INTO the input pair -- where
            # the two flows disagree by a fraction of a pixel the average is two
            # half-transparent copies of one stroke, not one sharp stroke.
            if args.flow_mode == 'anchor-avg':
                q01 = m.spynet(v0, v1)
                q10 = m.spynet(v1, v0)
                r01 = m.spynet(i0, i1)
                r10 = m.spynet(i1, i0)
                sv0 = y_np(flow_warp(v0, -tt * q01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                sv1 = y_np(flow_warp(v1, -((1 - tt) * q10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                si0 = y_np(flow_warp(i0, -tt * r01)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                si1 = y_np(flow_warp(i1, -((1 - tt) * r10))[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                pair_anchor = (0.5 * (sv0 + sv1), 0.5 * (si0 + si1))
            else:
                pair_anchor = pair_t
            if 'p' in _cap:
                _mv = y_np(_cap['p'][0][0].permute(1, 2, 0).float().cpu().numpy())
                _mi = y_np(_cap['p'][1][0].permute(1, 2, 0).float().cpu().numpy())
                pair_model = (_mv, _mi)
            fh = (0.5 * f01)[0].float().cpu().numpy()
            if DEGLOBAL:
                # A panning camera moves every pixel, so |tau f01| stops being a
                # "which pixels move" cue: the whole frame scores alike and the
                # top quartile is a coin toss.  Subtract the robust global
                # translation first, i.e. keep motion the pan does not explain.
                fh = fh - np.median(fh.reshape(2, -1), axis=1)[:, None, None]
            mag = np.linalg.norm(fh, axis=0)
        # Smooth before thresholding: raw |tau f01| is unreliable at the frame
        # border and on thin texture, and at the 30% level those pixels form
        # strips that dominate the drawn region while carrying no motion.  The
        # SAME smoothed mask scores the panels, so the outline is not a lie.
        from scipy import ndimage as ndi
        mags = ndi.gaussian_filter(mag, SMOOTH) if SMOOTH > 0 else mag
        msk = mags >= float(np.quantile(mags, 1.0 - QTOP))

        g = maxy_y(arr(dpath(s, 'vis', tm)), arr(dpath(s, 'ir', tm)))
        chroma = Image.open(dpath(s, 'vis', tm)).convert('RGB')
        size = (g.shape[1], g.shape[0])

        lum = {'floor': y_np((floor[0].permute(1, 2, 0)).cpu().numpy()),
               'ours': y_np((out[0].permute(1, 2, 0)).cpu().numpy())}
        _flows = {k.strip().lower() for k in args.flow_methods.split(',') if k.strip()}
        for k, fn in bl.items():
            if fn.name.lower() in _flows:
                if args.flow_mode == 'model-endpoints':
                    # fuse at both ends, then carry each fused frame to tau with
                    # our own endpoint flow (frozen flow + learned residual) and
                    # average.  The residual is differential, so where it is
                    # large the two copies land apart and the average shows two.
                    Fa = fn(y_np(arr(dpath(s, 'vis', a0))), y_np(arr(dpath(s, 'ir', a0))))
                    Fb = fn(y_np(arr(dpath(s, 'vis', a1))), y_np(arr(dpath(s, 'ir', a1))))
                    with torch.inference_mode():
                        wa = flow_warp(to3(Fa, dev), ep_d0)
                        wb = flow_warp(to3(Fb, dev), ep_dn)
                    y = (0.5 * (wa + wb))[0, 0].float().cpu().numpy()
                    ym, _ = lsq(y, g)
                    lum[fn.name] = np.clip(ym, 0, 1)
                    continue
                if args.flow_mode == 'anchor-avg':
                    # warp each modality to tau, average the two warps, then fuse
                    y = fn(*pair_anchor)
                    ym, _ = lsq(y, g)
                    lum[fn.name] = np.clip(ym, 0, 1)
                    continue
                # fuse first, interpolate second: the two fused endpoint frames
                # are carried to tau by a frozen flow estimator, then blended
                # 50/50.  Both estimators return the full Fa->Fb displacement,
                # so tau scales it; nothing else differs between the two runs.
                Fa = fn(y_np(arr(dpath(s, 'vis', a0))), y_np(arr(dpath(s, 'ir', a0))))
                Fb = fn(y_np(arr(dpath(s, 'vis', a1))), y_np(arr(dpath(s, 'ir', a1))))
                with torch.inference_mode():
                    if args.flow_est == 'rife':
                        # RifeFlow contract: flow_warp(Fa, -tau * f01) -> tau
                        f01, f10 = m.rife(to3(Fa, dev), to3(Fb, dev), t1)
                    else:
                        f01 = m.spynet(to3(Fa, dev), to3(Fb, dev))
                        f10 = m.spynet(to3(Fb, dev), to3(Fa, dev))
                    wa = flow_warp(to3(Fa, dev), -0.5 * f01)
                    wb = flow_warp(to3(Fb, dev), -0.5 * f10)
                y = (0.5 * (wa + wb))[0, 0].float().cpu().numpy()
            elif ORDER == 'model':
                y = fn(*pair_model)
            elif ORDER == 'aligned':
                # same construction as our own baseline: each modality carried to
                # tau by its own flow and averaged, then fused -- so the only
                # difference left between a black box and ours is the fusion rule
                y = fn(*pair_t)
            else:
                Fa = fn(y_np(arr(dpath(s, 'vis', a0))), y_np(arr(dpath(s, 'ir', a0))))
                Fb = fn(y_np(arr(dpath(s, 'vis', a1))), y_np(arr(dpath(s, 'ir', a1))))
                with torch.inference_mode():
                    _, _, mid = m.rife(to3(Fa, dev), to3(Fb, dev),
                                       torch.full((1,), 0.5, device=dev),
                                       return_image=True)
                y = mid[0, 0].float().cpu().numpy()
            ym, _ = lsq(y, g)
            lum[fn.name] = np.clip(ym, 0, 1)
        yu, _ = lsq(luma(uv.window(s, tm)), g)
        lum['UniVF'] = np.clip(yu, 0, 1)

        rgb = {k: colour(v, chroma, size) for k, v in lum.items()}
        pm = {k: psnr(lum[k][msk], g[msk]) for k in lum}

        gt_img = colour(g, chroma, size)
        rows.append(dict(gt_t=gt_img,
            note=note, t=tm, box=cbox, msk=msk, rgb=rgb, pm=pm,
            anchor_v=0.5 * (arr(dpath(s, 'vis', a0)) + arr(dpath(s, 'vis', a1))),
            anchor_i=0.5 * (arr(dpath(s, 'ir', a0)) + arr(dpath(s, 'ir', a1))),
            gt_v=arr(dpath(s, 'vis', tm)), gt_i=arr(dpath(s, 'ir', tm))))
        print('%-12s t=%3d mot-psnr %s' % (
            note, tm, ' '.join('%s=%.2f' % (k, pm[k]) for k in
                               ['CDDFuse', 'EMMA', 'DCEvo', 'UniVF', 'floor', 'ours'])))
    return rows


def to3(y, dev):
    t = torch.from_numpy(np.ascontiguousarray(y))[None, None].float().to(dev)
    return t.repeat(1, 3, 1, 1)


# ------------------------------------------------------------------- the sheet
def panel(d, name, crop):
    y0, x0, h, w = d['box']
    msk = d['msk']
    if name == 'strip':
        # full-frame row: where the slit sits; enlarged row: the scan itself
        return (d['strip_crop'] if crop else d['strip_full']), None
    if name == 'Vis':
        img = d['anchor_v']
    elif name == 'IR':
        img = stretch(d['anchor_i'])          # mapped once on the full frame
    elif name == 'GT':
        a, b = d['gt_v'], stretch(d['gt_i'])
        if crop:
            msk = msk[y0:y0 + h, x0:x0 + w]
            if GTZOOM == 'target':
                # the enlarged reference is the frame the numbers are scored
                # against, so a saturated highlight in every column is the
                # task's property, not a failure of the methods
                return d['gt_t'][y0:y0 + h, x0:x0 + w], msk
            a, b = a[y0:y0 + h, x0:x0 + w], b[y0:y0 + h, x0:x0 + w]
            if GTZOOM == 'vis':
                return a, msk
        return diag(a, b), msk
    else:
        img = d['rgb'][name]
    if crop:
        img = img[y0:y0 + h, x0:x0 + w]
    return img, None


def draw(rows, args):
    ncol = len(COLS)
    left, right, top, bot = 0.081, 0.996, 0.918, 0.010
    wspace, hspace = 0.052, 0.085
    usable = args.figw * (right - left)
    w = usable / (ncol + (ncol - 1) * wspace)
    rowh = w * 0.75
    hr = []
    for i in range(len(rows)):
        hr += [1.0, 1.0] + ([0.30] if i < len(rows) - 1 else [])
    nrow = len(hr)
    H = (rowh * sum(hr) * (1 + (nrow - 1) * hspace / nrow) / (top - bot))

    fig = plt.figure(figsize=(args.figw, H))
    gs = GridSpec(nrow, ncol, figure=fig, height_ratios=hr,
                  left=left, right=right, top=top, bottom=bot,
                  wspace=wspace, hspace=hspace)

    for i, d in enumerate(rows):
        r0 = 3 * i
        y0, x0, h, w_ = d['box']
        for c, name in enumerate(COLS):
            for rr, crop in ((r0, False), (r0 + 1, True)):
                ax = fig.add_subplot(gs[rr, c])
                img, msk = panel(d, name, crop)
                if msk is not None:
                    img = (dim_outside(img, msk, MO_K) if MO == 'dim'
                           else img)
                ax.imshow(img)
                # full-frame row only: the enlarged row is the reference the
                # columns are compared against, so it must not be tinted
                if msk is not None and MO != 'dim' and not crop \
                        and not (REG_FIRST_ONLY and i > 0):
                    add_motion(ax, msk, outline=MO != 'fill')
                if c >= 2 and not crop:
                    ax.add_patch(Rectangle((x0, y0), w_, h, fill=False,
                                           edgecolor='#ffd35a', lw=0.65))
                if c >= 3 and not crop and d['pm'].get(name) is not None:
                    tag(ax, '%.2f' % d['pm'][name])
                if c == 2 and not crop:
                    corner(ax, '$V$', 0.035, 0.965, 'left', 'top')
                    corner(ax, '$IR$', 0.965, 0.035, 'right', 'bottom')
                if i == 0 and not crop:
                    head, sub = HEADS[c]
                    ax.set_title(head + ('\n' + sub if sub else ''),
                                 fontsize=5.2, pad=2.5, linespacing=1.25)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_edgecolor('#999999')
                    sp.set_linewidth(0.35)
                if c == 0:
                    txt = ('%s\n$t{=}%d$' % (d['note'], d['t'])) if not crop else '$\\times3.6$'
                    ax.text(-0.05, 0.5, txt, transform=ax.transAxes, fontsize=4.9,
                            ha='right', va='center', linespacing=1.3)

    fig.savefig(args.out, dpi=300)
    print('wrote', args.out, ' %.2f x %.2f in' % (args.figw, H))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_scratch_hyp035/epoch_30.pth')
    ap.add_argument('--cfg', default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    ap.add_argument('--gap', type=int, default=8)
    ap.add_argument('--methods', default='cddfuse,emma,dcevo')
    ap.add_argument('--out', default='results_viz/paper/layout_v1.png')
    ap.add_argument('--figw', type=float, default=7.0)
    ap.add_argument('--cache', default='')
    ap.add_argument('--reuse', action='store_true')
    ap.add_argument('--mo', default='mark', choices=['dim', 'mark', 'fill'])
    ap.add_argument('--reg-first', type=int, default=0)
    ap.add_argument('--tint-a', type=float, default=-1.0)
    ap.add_argument('--bus-t', type=int, default=334)
    ap.add_argument('--bus-box', default='285,120,135,180')
    ap.add_argument('--qtop', type=float, default=0.30)
    ap.add_argument('--smooth', type=float, default=4.0)
    ap.add_argument('--deglobal', type=int, default=1)
    ap.add_argument('--order', default='aligned', choices=['aligned', 'fuse_first', 'model'])
    ap.add_argument('--k', type=float, default=0.40)
    ap.add_argument('--gtzoom', default='target', choices=['split', 'vis', 'target'])
    # Columns to drop.  'floor' is our own ablative baseline, not a comparison
    # method; the figure of record draws only the published methods plus ours,
    # and the three numbers for that baseline are quoted in the caption text.
    ap.add_argument('--drop', default='')
    # One extra column on the right: 'strip' = a narrow window unrolled in tau
    # (see make_strip_col.py).  Empty keeps the published layout.
    ap.add_argument('--extra', default='', choices=['', 'strip'])
    # These baselines fuse at each endpoint first, then a frozen flow estimator
    # carries the two fused frames to tau.  Every other column keeps its own
    # pipeline.  --flow-est picks the estimator, so the RIFE and SpyNet runs are
    # the same construction with one variable changed.
    ap.add_argument('--flow-methods', default='')
    ap.add_argument('--flow-est', default='spynet', choices=['spynet', 'rife'])
    # Where the flow acts.  'ep-fuse': fuse at both endpoints, then carry the two
    # fused frames to tau.  'anchor-avg': carry the two anchors of each modality
    # to tau, average them, then fuse -- the variant that ghosts the input pair.
    ap.add_argument('--flow-mode', default='ep-fuse',
                    choices=['ep-fuse', 'anchor-avg', 'model-endpoints'])
    # For 'model-endpoints': a second checkpoint whose endpoint flow (frozen flow
    # PLUS the learned residual r0/rN) carries the fused end frames to tau.  Only
    # the 'endpoints' runs put a differential residual there -- in the 'fused'
    # runs r0 == rN, so the average could not be pushed apart.
    ap.add_argument('--flow-ckpt', default='')
    ap.add_argument('--flow-cfg',
                    default='configs/train/train-m3svd-tri-hyp035-e30.yaml')
    args = ap.parse_args()
    global COLS, HEADS
    _drop = {c for c in args.drop.split(',') if c}
    if _drop:
        _keep = [i for i, c in enumerate(COLS) if c not in _drop]
        COLS = [COLS[i] for i in _keep]
        HEADS = [HEADS[i] for i in _keep]
    if args.extra:
        COLS = COLS + [args.extra]
        HEADS = HEADS + [('slit scan', '$\\tau$: 0.1$\\to$0.9, $\\times$9')]
    global GTZOOM, MO, MO_K
    GTZOOM = args.gtzoom
    MO, MO_K = args.mo, args.k
    global QTOP, BUS, SMOOTH, DEGLOBAL, REG_FIRST_ONLY, ORDER
    ORDER = args.order
    QTOP, SMOOTH, DEGLOBAL = args.qtop, args.smooth, bool(args.deglobal)
    REG_FIRST_ONLY = bool(args.reg_first)
    global TINT_A
    if args.tint_a >= 0:
        TINT_A = args.tint_a
    BUS = (args.bus_t, tuple(int(v) for v in args.bus_box.split(',')))
    if not args.cache:
        args.cache = 'results_viz/paper/lc_t%d_q%d_s%d_g%d_%s_b%s.pkl' % (
            args.bus_t, int(100 * args.qtop), int(args.smooth),
            int(bool(args.deglobal)), args.order, args.bus_box.replace(',', '-'))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if args.reuse and os.path.exists(args.cache):
        with open(args.cache, 'rb') as f:
            rows = pickle.load(f)
        print('reused', args.cache)
    else:
        rows = build_data(args)
        with open(args.cache, 'wb') as f:
            pickle.dump(rows, f)
        print('cached', args.cache)
    draw(rows, args)


if __name__ == '__main__':
    main()
