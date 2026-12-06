"""Is the candidate grid the right size, and can a pure matching cost find the
displacement at all?

The calibrator searches at 1/4 resolution with offsets in that grid's pixels, so
an offset of 8 means 32 full-resolution pixels.  The correction we measured as
needed is 5.78 px full-resolution, i.e. 1.4 px on the search grid -- so the
current grid may be spending all its candidates far outside the useful range.

This script answers both questions without training: it evaluates the same
matching cost with hand-built offsets, using raw luma (and a fixed Laplacian
high-pass) instead of learned features, and reports PSNR after fusing with the
warped infrared -- the same criterion eval_tau uses.

No training, no learned parameters.  If a hand-made cost cannot beat the anchor
flow, the search structure itself is wrong and no amount of training fixes it.
"""
import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from eval_tau import path, arr, tensor, y_np, np_img, maxy, maxy_y, psnr, D
from demo_fusion import load_model
from models.gaussian_fusion import flow_warp


def highpass(x):
    """Fixed 3x3 Laplacian: illumination-invariant-ish, no parameters."""
    k = torch.tensor([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]],
                     dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return F.conv2d(x, k, padding=1)


def grid(offsets, scale, dtype, dev):
    o = torch.tensor(offsets, dtype=dtype, device=dev)
    gy, gx = torch.meshgrid(o, o, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], 1), len(o) ** 2


def sample(feat, disp):
    """Sample feat at x + disp, disp in pixels of feat's own grid."""
    B, C, h, w = feat.shape
    ys = torch.linspace(-1, 1, h, dtype=feat.dtype, device=feat.device)
    xs = torch.linspace(-1, 1, w, dtype=feat.dtype, device=feat.device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    g = torch.stack([gx, gy], 0).unsqueeze(0).expand(B, -1, -1, -1)
    dn = torch.stack([disp[:, 0] * 2.0 / max(w - 1, 1),
                      disp[:, 1] * 2.0 / max(h - 1, 1)], 1)
    return F.grid_sample(feat, (g + dn).permute(0, 2, 3, 1), mode="bilinear",
                         padding_mode="border", align_corners=True)


def search(va, vb, ia, ib, da, db, offsets, scale, temp):
    """Return the expected offset (search-grid px) for the A side."""
    K = len(offsets)
    offs = offsets.view(1, K, 2, 1, 1)
    h, w = va.shape[-2:]
    B = va.shape[0]
    vb_s = sample(vb, db)
    ib_s = sample(ib, db)
    dk = (da.unsqueeze(1) - offs).reshape(B * K, 2, h, w)
    sa = sample(va.repeat_interleave(K, 0), dk)
    si = sample(ia.repeat_interleave(K, 0), dk)
    # normalised cross correlation instead of an L1 difference: the two frames
    # differ in exposure, so an L1 cost is minimised by whatever offset best
    # matches brightness, not structure
    cb = vb_s.repeat_interleave(K, 0)
    bb = ib_s.repeat_interleave(K, 0)
    ca = -(F.normalize(sa, dim=1) * F.normalize(cb, dim=1)).sum(1, keepdim=True)
    ci = -(F.normalize(si, dim=1) * F.normalize(bb, dim=1)).sum(1, keepdim=True)
    cost = (ca + ci).view(B, K, h, w)
    wgt = torch.softmax(-cost / temp, dim=1)
    return (wgt.unsqueeze(2) * offs).sum(1), cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="save/run_tri_v2/best.pth")
    ap.add_argument("--config", default="configs/train/train-m3svd-tri-v2.yaml")
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.01)
    ap.add_argument("--out", default="results_viz/flowgrid")
    args = ap.parse_args()

    dev = "cuda"
    model = load_model(args.ckpt, args.config, dev).eval()

    # candidate sets, in SEARCH-grid pixels; full-res span is shown in the print
    sets = {
        "anchor only":        [0.0],
        "±1,2,4   (=4,8,16px)": [-4, -2, -1, 0.0, 1, 2, 4],
        "±0.5,1,2 (=2,4,8px)":  [-2, -1, -0.5, 0.0, 0.5, 1, 2],
        "±2,4,8   (=8,16,32px)": [-8, -4, -2, 0.0, 2, 4, 8],
        "dense 1/4 step":     [-8, -7.75, -7.5, -4, -2, -1, -0.5, -0.25, 0.0,
                               0.25, 0.5, 1, 2, 4, 7.5, 7.75, 8],
    }

    scenes = sorted(os.listdir(os.path.join(D, "visible_Enhance")))
    res = {k: [] for k in sets}
    res["RIFE anchor (no search)"] = []

    done = 0
    for s in scenes:
        n = len(glob.glob(os.path.join(D, "visible_Enhance", s, "*.png")))
        if n < 10:
            continue
        a0 = max(1, (n - 8) // 2)
        a1, tm = a0 + 8, a0 + 4
        v0, v1 = tensor(path(s, "vis", a0), dev), tensor(path(s, "vis", a1), dev)
        i0, i1 = tensor(path(s, "ir", a0), dev), tensor(path(s, "ir", a1), dev)
        with torch.inference_mode():
            model.arm_flow_selfsup()
            model(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
            f01, f10 = model._flow_cache[0], model._flow_cache[1]
            if01, if10 = model.rife(i0, i1, torch.full((1,), 0.5, device=dev))
            tt = torch.full((1, 1, 1, 1), 0.5, device=dev, dtype=v0.dtype)
            wi = np_img(flow_warp(i0, -tt * if01))

            # features: luma + fixed high-pass, at the search resolution
            hh, ww = max(8, v0.shape[2] // args.scale), max(8, v0.shape[3] // args.scale)
            def feat(x):
                g = x.mean(1, keepdim=True)
                g = F.interpolate(g, (hh, ww), mode="bilinear", align_corners=False)
                return torch.cat([g, highpass(g)], 1)
            fva, fvb = feat(v0), feat(v1)
            fia, fib = feat(i0), feat(i1)

            sc = args.scale
            da = -F.interpolate(tt * f01, size=(hh, ww), mode="bilinear",
                               align_corners=False) / sc
            db = -F.interpolate((1 - tt) * f10, size=(hh, ww), mode="bilinear",
                               align_corners=False) / sc
            da = torch.clamp(da, -32.0, 32.0)
            db = torch.clamp(db, -32.0, 32.0)

            base = np_img(flow_warp(v0, -tt * f01))
            res["RIFE anchor (no search)"].append(
                (psnr(y_np(maxy(base, wi)), maxy_y(arr(path(s, "vis", tm)), arr(path(s, "ir", tm)))), 0.0))

            for name, off_list in sets.items():
                offs, K = grid(off_list, sc, v0.dtype, dev)
                r_small, _ = search(fva, fvb, fia, fib, da, db, offs, s, args.temp)
                r_full = F.interpolate(r_small, size=flow_warp(v0, -tt * f01).shape[-2:],
                                       mode="bilinear", align_corners=False) * sc
                w = np_img(flow_warp(v0, -(tt * f01 + r_full)))
                g = maxy_y(arr(path(s, "vis", tm)), arr(path(s, "ir", tm)))
                mag = r_full[0].norm(dim=0).cpu().numpy()
                res[name].append((psnr(y_np(maxy(w, wi)), g), float(np.median(mag))))

        done += 1
        if done >= args.clips:
            break

    print("\n=== pure matching cost, no training (%d clips, gap 8, tau 0.5) ===" % done)
    print("%-28s %8s %8s %8s" % ("candidate set", "PSNR", "vs anchor", "|off| med"))
    ref = np.mean([r[0] for r in res["RIFE anchor (no search)"]])
    for name in res:
        v = res[name]
        m = np.mean([r[0] for r in v])
        mo = np.mean([r[1] for r in v])
        print("%-28s %8.3f %+8.3f %8.2f" % (name, m, m - ref, mo))


if __name__ == "__main__":
    main()
