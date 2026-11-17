"""Measure the raw scale and gradient share of the two Round-42 loss terms.

Run on athena BEFORE launching Round 42.  The point is to pick lambda_grid and
lambda_ghost from measured numbers instead of guessing:

  * raw value of every active loss on real training batches, from the v2 ckpt
    (the checkpoint Round 42 starts from);
  * RMS of d(loss)/d(fused) for each term, so the two new terms can be weighted
    to a known fraction of the main objective's update;
  * fraction of pixels the one-sided penalties actually activate on, because a
    term that fires on 0.01% of pixels cannot correct a visible artefact;
  * sanity check that the 2x2 checker kernel responds to a period-2 grid and
    not to a smooth ramp, plus a demonstration that the OLD (distance-2) kernel
    was blind to it.

Usage:
    CUDA_VISIBLE_DEVICES=0 python experiments/diag/measure_scales.py --gpu 0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

GF = '/home/athena/code/GaussianFusion'
sys.path.insert(0, GF)
os.chdir(GF)

import kornia  # noqa: E402
from train import FusionLoss, make_data_loader, fusion_target, handover_gate  # noqa: E402
from demo_fusion import load_model  # noqa: E402


def checker(y):
    """2x2 diagonal difference; |r| equals the amplitude of a checkerboard."""
    ul = y[:, :, :-1, :-1]
    ur = y[:, :, :-1, 1:]
    dl = y[:, :, 1:, :-1]
    dr = y[:, :, 1:, 1:]
    return (ul - ur - dl + dr) * 0.5


def checker_old(y):
    """The kernel in the first draft of patch_train_grid.py (distance 2)."""
    ul = torch.zeros_like(y); ul[:, :, 1:, 1:] = y[:, :, :-1, :-1]
    ur = torch.zeros_like(y); ur[:, :, 1:, :-1] = y[:, :, :-1, 1:]
    dl = torch.zeros_like(y); dl[:, :, :-1, 1:] = y[:, :, 1:, :-1]
    return (ul - ur - dl + y) * 0.5


def kernel_selftest():
    h = w = 32
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    grid = ((xx + yy) % 2).float()[None, None] * 0.2       # amplitude 0.2
    ramp = (xx.float() / w * 0.2)[None, None]
    for name, img in [('checker amp=0.2', grid), ('smooth ramp', ramp)]:
        print('  %-18s new |r| mean = %8.5f   old |r| mean = %8.5f'
              % (name, checker(img).abs().mean().item(),
                 checker_old(img).abs().mean().item()))
    print('  (the OLD kernel must read ~0 on the checker; the NEW one ~0.2)')


def build_criterion(cfg, with_tsr=False):
    kw = dict(
        lambda_int=cfg.get('lambda_int', 1.0),
        lambda_lap=cfg.get('lambda_lap', 0.0),
        lambda_color=cfg.get('lambda_color', 1.0),
        lambda_grad=cfg.get('lambda_grad', 5.0),
        lambda_ssim=cfg.get('lambda_ssim', 0.0),
        lambda_edge=cfg.get('lambda_edge', 0.0),
        edge_gamma=cfg.get('edge_gamma', 1.0),
        lambda_ghost=cfg.get('lambda_ghost', 0.0),
        lambda_tsr=cfg.get('lambda_tsr', 0.0) if with_tsr else 0.0,
        lambda_sharp=cfg.get('lambda_sharp', 0.0) if with_tsr else 0.0,
        tsr_contrast=cfg.get('tsr_contrast', 1.0),
        tsr_handover=cfg.get('tsr_handover', True),
        chroma_reproject=cfg.get('chroma_reproject', False),
    )
    # lambda_grid is deliberately absent: at measurement time train.py is not
    # patched yet, and FusionLoss' default (0) must be used for the baseline.
    return FusionLoss(**kw), kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='save/run_sharp_v2/best.pth')
    ap.add_argument('--config', default='configs/train/train-m3svd-sharp_v2.yaml')
    ap.add_argument('--candidate', default='configs/train/train-m3svd-sharp_v4.yaml')
    ap.add_argument('--batches', type=int, default=12)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--out', default='save/measure_scales.json')
    args = ap.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))
    cand = yaml.safe_load(open(args.candidate, encoding='utf-8'))

    print('=== checker kernel selftest ===')
    kernel_selftest()

    model = load_model(args.ckpt, args.config, device).eval()
    loader = make_data_loader(cfg)
    criterion, kw = build_criterion(cand, with_tsr=True)

    accum = {}

    def add(k, v):
        accum.setdefault(k, []).append(float(v))

    n = 0
    for bi, batch in enumerate(loader):
        if bi >= args.batches:
            break
        g = lambda k: batch[k].to(device, non_blocking=True)
        v0, i0 = g('vis_anchor0'), g('ir_anchor0')
        v1, i1 = g('vis_anchor1'), g('ir_anchor1')
        vgt, igt = g('vis_gt'), g('ir_gt')
        tau, scale = g('tau'), g('scale')
        tau2 = g('tau2') if 'tau2' in batch else None
        vgt2 = g('vis_gt2') if 'vis_gt2' in batch else None
        igt2 = g('ir_gt2') if 'ir_gt2' in batch else None

        # no_grad (not inference_mode): the output must stay a normal tensor so
        # we can later ask for its gradient with respect to the loss terms.
        with torch.no_grad():
            p = model(v0, i0, v1, i1, scale=scale, tau=tau).clamp(0, 1)
            p2 = (model(v0, i0, v1, i1, scale=scale, tau=tau2).clamp(0, 1)
                  if tau2 is not None else None)

        # FusionLoss performs the chroma reprojection internally when the flag
        # is on. Replacing only CbCr leaves Y untouched, so the grid/ghost terms
        # computed below from p's luminance are on exactly the same image.
        p = p.detach().requires_grad_(True)
        p2 = p2.detach().requires_grad_(True) if p2 is not None else None

        fy = kornia.color.rgb_to_ycbcr(p)[:, 0:1]
        vy = kornia.color.rgb_to_ycbcr(vgt)[:, 0:1]
        ti = torch.max(vy, igt[:, 0:1])

        # ---- main objective (everything already in train.py) ----
        with torch.no_grad():
            vm = 0.5 * (v0 + v1)
            im = 0.5 * (i0 + i1)
            ghost_ref = torch.maximum(
                kornia.color.rgb_to_ycbcr(vm)[:, 0:1],
                kornia.color.rgb_to_ycbcr(im)[:, 0:1]).clamp(0, 1)
        tsr_pair = None
        if p2 is not None and vgt2 is not None:
            tsr_pair = dict(frame_a=p, frame_b=p2,
                            target_a=fusion_target(vgt, igt),
                            target_b=fusion_target(vgt2, igt2))
            if kw['tsr_handover']:
                tsr_pair['gate'] = handover_gate(vgt, igt, vgt2, igt2)

        total, loss_dict = criterion(
            p, vgt, igt, fused2=p2, vis_gt2=vgt2, ir_gt2=igt2,
            blend_ref=0.5 * (v0 + v1), ghost_ref=ghost_ref,
            tsr_pair=tsr_pair)
        add('TOTAL', total.item())
        for k, v in loss_dict.items():
            add('raw_' + k, v)

        # ---- the two new terms, measured independently ----
        with torch.no_grad():
            rt = checker(ti).abs()
        rp = checker(fy).abs()
        excess = torch.relu(rp - rt)
        L_grid = excess.mean()
        add('raw_loss_grid', L_grid.item())
        add('grid_active_frac', (excess > 0).float().mean().item())
        add('grid_excess_mean', excess.mean().item())
        add('grid_pred_resp', rp.mean().item())
        add('grid_target_resp', rt.mean().item())
        add('grid_oldkernel', checker_old(fy).abs().mean().item())

        gdir = ghost_ref - ti
        gdir = gdir / (gdir.pow(2).mean(dim=(2, 3), keepdim=True).sqrt() + 1e-6)
        e = fy - ti
        proj = torch.relu(e * gdir)
        L_ghost = (proj ** 2).mean()
        add('raw_loss_ghost', L_ghost.item())
        add('ghost_active_frac', (proj > 0).float().mean().item())

        # ---- gradient RMS on `p` (what the optimiser actually sees) ----
        def grms(loss):
            grad = torch.autograd.grad(loss, p, retain_graph=True)[0]
            return grad.pow(2).mean().sqrt().item()

        add('grad_TOTAL', grms(total))
        add('grad_unit_grid', grms(L_grid))
        add('grad_unit_ghost', grms(L_ghost))
        n += 1

    print('\n=== measured on %d real training batches (v2 ckpt) ===' % n)
    print('%-26s %12s %12s' % ('term', 'mean', 'std'))
    keys = [k for k in accum if k.startswith('raw_') or k.startswith('grad_')
            or k in ('TOTAL', 'grid_active_frac', 'ghost_active_frac')]
    for k in sorted(keys):
        v = np.array(accum[k])
        print('%-26s %12.6g %12.6g' % (k, v.mean(), v.std()))

    print('\n=== implied lambda for a target gradient share ===')
    g_tot = np.mean(accum['grad_TOTAL'])
    for term in ('grid', 'ghost'):
        g1 = np.mean(accum['grad_unit_' + term])
        print(' %-6s unit-grad RMS %.4g ; main %.4g ; ratio(λ=1) %.3f%%'
              % (term, g1, g_tot, 100 * g1 / max(g_tot, 1e-12)))
        for share in (0.05, 0.10, 0.20, 0.35, 0.50):
            lam = share * g_tot / max(g1, 1e-12)
            print('    share %4.0f%% -> lambda_%s = %8.2f (weighted value %.5g)'
                  % (share * 100, term, lam,
                     lam * np.mean(accum['raw_loss_' + term])))

    out = {k: dict(mean=float(np.mean(v)), std=float(np.std(v)))
           for k, v in accum.items()}
    out['_meta'] = dict(ckpt=args.ckpt, config=args.config,
                        candidate=args.candidate, batches=n,
                        grad_total_rms=float(g_tot))
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    print('\nsaved', args.out)


if __name__ == '__main__':
    main()
