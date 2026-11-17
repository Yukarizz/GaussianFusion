"""Score the motion metrics (BiSWE / MS2R) on the standard 3-frame protocol.

Why this script exists: PSNR and the ghost coefficient both compare a single
frame against a single target. BiSWE and MS2R ask a different question -- is the
sequence temporally coherent -- and they can be gamed: a linear blend of two
displaced frames is *perfectly* self-consistent, because the flow between two
identical ghosted frames is zero. So the arms below always include

    gt      F_t = ftgt(vis_t, ir_t)      the true fusion target
    blend   F_t = ftgt(mean of anchors)  the naive double exposure

Without `gt` there is no way to tell a good number from a degenerate one; without
`blend` there is no way to see the direction the metric actually rewards.

Arms
    gt          ground-truth fusion target (metric floor given a perfect output)
    blend       naive anchor mean (the ghost this project removes)
    reg         maxY regression path            save/run_reg_v1/best.pth
    gauss       render path, y_hard_fuse off    save/run_gauss_v1/best.pth
    gauss_yhf   render path, y_hard_fuse on     save/run_gauss_v1/best.pth

Protocol matches evaluate_metrics.py: for every interior frame t the model sees
anchors (t-1, t+1) with tau=0.5, and BiSWE/MS2R are computed on clips
[F_{t-1}, F_t, F_{t+1}] against [vis] and [ir] three-frame references.

Usage
    python experiments/diag/eval_motion.py --arms gt,blend,gauss_yhf \
        --per_video 6 --out save/motion_probe.json
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('OVERFIT_REGRESS_OUT', '0')
sys.path.insert(0, '.')

import kornia
import torch
import yaml
from PIL import Image
from torchvision import transforms

import metrics as M
import models
import torch.nn.functional as Fnn

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
to_t = transforms.ToTensor()
TAU = 0.5
LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]])


def ftgt(v, i):
    """The fusion target: max luminance, visible chroma."""
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load_sd(ckpt):
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    return {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}


class Arm:
    """One output path. Holds its own model instance because res_anchor_gauss and
    y_hard_fuse are construction arguments, not runtime switches."""

    def __init__(self, name, device, ckpt_gauss='save/run_gauss_v1/best.pth',
                 cfg_yhf='configs/train/train-m3svd-yhf480x3.yaml',
                 cfg_gauss='configs/train/train-m3svd-gauss.yaml'):
        self.name = name
        self.device = device
        self.model = None
        self.regress = False
        if name == 'gt' or name == 'blend':
            return
        if name == 'reg':
            cfg_path, ckpt, self.regress = 'configs/train/train-m3svd-rife.yaml', 'save/run_reg_v1/best.pth', True
        elif name == 'gauss':
            cfg_path, ckpt = cfg_gauss, ckpt_gauss
        elif name == 'gauss_yhf':
            cfg_path, ckpt = cfg_yhf, ckpt_gauss
        else:
            raise ValueError(name)
        cfg = yaml.safe_load(open(cfg_path))
        self.model = models.make(cfg['model']).to(device).eval()
        missing = self.model.load_state_dict(load_sd(ckpt), strict=False).missing_keys
        if missing:
            print('[%s] WARN missing %d keys %s' % (name, len(missing), missing[:2]))
        self.tag = '%s <- %s' % (name, ckpt)
        self.cfg_path = cfg_path

    def fused_at(self, vis, ir, k, a, b, tau):
        """F_k rendered from the anchor pair (a, b) at position tau.

        For the model arms `a`/`b` may differ from k-1/k+1: with a shared anchor
        pair the three frames of one clip come from the same splatting pass, so
        nothing can flicker between them except tau.
        """
        if self.name == 'gt':
            return ftgt(vis[k], ir[k])
        if self.name == 'blend':
            # The baseline is always the naive per-frame midpoint; letting it
            # share our anchors would only make it a worse ghost, i.e. flatter
            # us for free.
            return ftgt(0.5 * vis[k - 1] + 0.5 * vis[k + 1],
                        0.5 * ir[k - 1] + 0.5 * ir[k + 1])
        os.environ['OVERFIT_REGRESS_OUT'] = '1' if self.regress else '0'
        y = self.model(vis[a], ir[a], vis[b], ir[b], scale=(1.0, 1.0), tau=tau)
        y = y[0] if isinstance(y, tuple) else y
        return y.clamp(0, 1)


@torch.no_grad()
def biswe_ref_flow(flow_eval, g_clip, r1_clip):
    """BiSWE with the motion field taken from the visible reference.

    The published BiSWE computes flow on the generated clip itself. That is
    valid for a generated video whose frames are all footage of the same scene,
    but the fusion target here is a per-pixel max over two modalities: the
    luminance texture changes source from frame to frame, so flow computed on
    it is noisy and the metric ends up punishing sharp output (the true target
    scores worse than a linear blend). Taking the field from the visible pass
    instead asks the question we actually care about -- does the fused frame
    move the way the real scene moves -- and stays well defined because the
    visible modality has real texture everywhere the scene is visible.
    """
    B = g_clip.shape[0]
    f_p = flow_eval.flow_net(r1_clip[:, 1], r1_clip[:, 0])
    f_n = flow_eval.flow_net(r1_clip[:, 1], r1_clip[:, 2])
    # forward-backward consistency from the visible pass
    fb_p = flow_eval.flow_net(r1_clip[:, 0], r1_clip[:, 1])
    fb_n = flow_eval.flow_net(r1_clip[:, 2], r1_clip[:, 1])
    fb_p = flow_eval.flow_warp(fb_p, f_p)
    fb_n = flow_eval.flow_warp(fb_n, f_n)
    occ_p = ((f_p + fb_p).norm(p=2, dim=1) < flow_eval.occ_threshold).float()
    occ_n = ((f_n + fb_n).norm(p=2, dim=1) < flow_eval.occ_threshold).float()

    cur, prev, nxt = g_clip[:, 1], g_clip[:, 0], g_clip[:, 2]
    err_p = (occ_p * (cur - flow_eval.flow_warp(prev, f_p)).abs().mean(1)
             * M.BISWE_INTENSITY_SCALE)
    err_n = (occ_n * (cur - flow_eval.flow_warp(nxt, f_n)).abs().mean(1)
             * M.BISWE_INTENSITY_SCALE)
    ep = err_p.sum(dim=(1, 2)) / (occ_p.sum(dim=(1, 2)) + 1e-10)
    en = err_n.sum(dim=(1, 2)) / (occ_n.sum(dim=(1, 2)) + 1e-10)
    return ep + en


def video_list(sel):
    names = sorted(d.name for d in VID.iterdir() if d.is_dir())
    if sel:
        want = [s.strip() for s in sel.split(',') if s.strip()]
        names = [n for n in names if n in want]
        if not names:
            raise SystemExit('no video matched %s' % sel)
    return names


def clip_starts(n, per_video):
    """Evenly spaced clip centres in [2, n-3] so long videos do not dominate."""
    lo, hi = 2, n - 3
    if hi < lo:
        return []
    if per_video >= hi - lo + 1:
        return list(range(lo, hi + 1))
    step = (hi - lo) / float(per_video - 1) if per_video > 1 else 0
    return sorted({int(round(lo + i * step)) for i in range(per_video)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='gt,blend,gauss_yhf')
    ap.add_argument('--videos', default=None, help='comma separated clip names')
    ap.add_argument('--per_video', type=int, default=6)
    ap.add_argument('--out', default='save/motion_probe.json')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--ckpt_gauss', default='save/run_gauss_v1/best.pth',
                    help='weights for the gauss / gauss_yhf arms')
    ap.add_argument('--cfg_yhf', default='configs/train/train-m3svd-yhf480x3.yaml',
                    help='config with y_hard_fuse on, used by the gauss_yhf arm')
    ap.add_argument('--cfg_gauss', default='configs/train/train-m3svd-gauss.yaml',
                    help='config with y_hard_fuse off, used by the gauss arm')
    ap.add_argument('--no_occ', action='store_true', help='BiSWE without occlusion mask')
    ap.add_argument('--anchor_gap', type=int, default=0,
                    help='0 = each frame from its own (k-1, k+1) anchors; '
                         'G>=4 = the whole 3-frame clip from one (s-G/2, s+G/2) '
                         'pair, with tau stepping 1/G. Shares one splatting pass '
                         'so temporal coherence is structural rather than learned.')
    ap.add_argument('--anchor_mode', default='shared', choices=('shared', 'per_frame'),
                    help='with --anchor_gap G: shared = one (s-G/2, s+G/2) pair for the '
                         'whole clip; per_frame = each frame from its own (k-G/2, k+G/2) '
                         'at tau 0.5. Same displacement, only the support differs, so '
                         'the gap between the two isolates temporal coherence.')
    ap.add_argument('--spatial', action='store_true',
                    help='also record PSNR / sharpness against the frame target')
    ap.add_argument('--biswe_flow', default='self', choices=('self', 'ref', 'both'),
                    help='self = flow on the fused clip (published); ref = flow from '
                         'the visible pass; both = record each separately')
    a = ap.parse_args()

    device = torch.device('cuda')
    names = video_list(a.videos)
    arms = [x.strip() for x in a.arms.split(',') if x.strip()]
    print('videos %d  arms %s  per_video %d' % (len(names), arms, a.per_video), flush=True)

    flow_eval = M.build_flow_metrics(device)
    tau = torch.tensor([TAU], device=device)

    res = {arm: {'per_clip': [], 'per_video': {}} for arm in arms}
    built = {}
    t_start = time.time()

    for vi, vn in enumerate(names):
        vf = sorted((VID / vn).glob('*.png'))
        n = len(vf)
        starts = clip_starts(n, a.per_video)
        if not starts:
            print('skip %s (n=%d too short)' % (vn, n), flush=True)
            continue

        cache = {}

        def frame(idx):
            if idx not in cache:
                cache[idx] = (
                    to_t(Image.open(vf[idx]).convert('RGB')).unsqueeze(0).to(device),
                    to_t(Image.open(IRDIR / vn / vf[idx].name).convert('RGB')).unsqueeze(0).to(device),
                )
            return cache[idx]

        for arm in arms:
            if arm not in built:
                built[arm] = Arm(arm, device, a.ckpt_gauss, a.cfg_yhf, a.cfg_gauss)
            A = built[arm]
            rows = []
            G = a.anchor_gap
            half = G // 2 if G >= 4 else 1
            for s in starts:
                need = list(range(s - half - 1, s + half + 2))
                if need[0] < 0 or need[-1] > n - 1:
                    continue
                vis = {k: frame(k)[0] for k in need}
                ir = {k: frame(k)[1] for k in need}
                with torch.inference_mode():
                    F = {}
                    for k in (s - 1, s, s + 1):
                        if G >= 4 and a.anchor_mode == 'shared':
                            aa, bb = s - half, s + half
                            tk = torch.tensor([(k - aa) / float(G)], device=device)
                        elif G >= 4:
                            aa, bb = k - half, k + half
                            tk = tau
                        else:
                            aa, bb, tk = k - 1, k + 1, tau
                        F[k] = A.fused_at(vis, ir, k, aa, bb, tk)
                    g_clip = torch.stack([F[s - 1][0], F[s][0], F[s + 1][0]]).unsqueeze(0)
                    r1_clip = torch.stack([vis[s - 1][0], vis[s][0], vis[s + 1][0]]).unsqueeze(0)
                    r2_clip = torch.stack([ir[s - 1][0], ir[s][0], ir[s + 1][0]]).unsqueeze(0)
                    rec = dict(video=vn, t=s)
                    if a.biswe_flow in ('self', 'both'):
                        rec['biswe'] = float(flow_eval.biswe(
                            g_clip, r1_clip, r2_clip, use_occlusion=not a.no_occ))
                    if a.biswe_flow in ('ref', 'both'):
                        rec['biswe_ref'] = float(biswe_ref_flow(flow_eval, g_clip, r1_clip))
                    rec['ms2r'] = float(flow_eval.ms2r(g_clip, r1_clip, r2_clip))
                    if a.spatial:
                        T = ftgt(vis[s], ir[s])
                        rec['psnr'] = float(-10 * torch.log10(
                            ((F[s] - T) ** 2).mean() + 1e-12))
                        k_lap = LAP.to(device).view(1, 1, 3, 3)
                        glow = kornia.color.rgb_to_grayscale
                        rec['sharp'] = float(
                            Fnn.conv2d(glow(F[s]), k_lap, padding=1).var()
                            / (Fnn.conv2d(glow(T), k_lap, padding=1).var() + 1e-12))
                rows.append(rec)
            # drop the frame cache between arms so peak memory stays at one arm
            torch.cuda.empty_cache()
            store = res[arm]['per_video'].setdefault(vn, [])
            store.extend(rows)
            res[arm]['per_clip'].extend(rows)
            def _m(key):
                v = [r[key] for r in rows if key in r]
                return sum(v) / len(v) if v else float('nan')
            print('  %-10s %-9s clips %d  biswe %6.3f  biswe_ref %6.3f  ms2r %6.4f  (%.0fs)'
                  % (arm, vn, len(rows), _m('biswe'), _m('biswe_ref'), _m('ms2r'),
                     time.time() - t_start), flush=True)

    print('\n=== summary ===')
    summary = {}
    for arm in arms:
        rows = res[arm]['per_clip']
        if not rows:
            continue
        def _m(key):
            v = [r[key] for r in rows if key in r]
            return sum(v) / len(v) if v else float('nan')
        summary[arm] = dict(biswe=_m('biswe'), biswe_ref=_m('biswe_ref'),
                            ms2r=_m('ms2r'), psnr=_m('psnr'), sharp=_m('sharp'),
                            clips=len(rows))
        print('  %-10s clips %4d  BiSWE %6.3f  BiSWE_ref %6.3f  MS2R %6.4f'
              '  PSNR %6.2f  sharp %5.2f'
              % (arm, len(rows), _m('biswe'), _m('biswe_ref'), _m('ms2r'),
                 _m('psnr'), _m('sharp')))

    Path(a.out).write_text(json.dumps(dict(summary=summary, arms=res,
                                           config=vars(a)), indent=1))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
