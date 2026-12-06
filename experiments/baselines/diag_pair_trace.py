"""Which call produces the pair the model fuses, and why is it softer than the
pair we rebuild from the frozen flows?

Records every `_maxy_fuse` call and every `flow_warp` call during one forward,
then compares the recorded visible channel with the pair we build outside.

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python experiments/baselines/diag_pair_trace.py
"""
import sys

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.insert(0, '.')
import models.gaussian_fusion as GF
from demo_fusion import load_model
from eval_tau import arr, path as dpath, y_np

to_t = T.ToTensor()
y0, x0, h, w = 292, 125, 62, 178


def lap(c):
    return 4 * c[1:-1, 1:-1] - c[:-2, 1:-1] - c[2:, 1:-1] - c[1:-1, :-2] - c[1:-1, 2:]


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-12))


def main():
    s, t, gap = '1230_1154', 334, 8
    a0, a1 = t - gap // 2, t + gap // 2
    m = load_model('save/run_scratch_hyp035/epoch_30.pth',
                   'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()

    g = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
    v0, v1, i0, i1 = g('vis', a0), g('vis', a1), g('ir', a0), g('ir', a1)
    tt = torch.full((1, 1, 1, 1), 0.5, device='cuda')

    # ---- record every fusion call
    calls = []
    orig_fuse = m._maxy_fuse

    def spy_fuse(v, i):
        calls.append(dict(
            v=v.detach().float().clone(), i=i.detach().float().clone(),
            vmean=float(v.mean()), imean=float(i.mean()),
            vshape=tuple(v.shape)))
        return orig_fuse(v, i)

    m._maxy_fuse = spy_fuse

    # ---- record every warp
    warps = []
    orig_warp = GF.flow_warp

    def spy_warp(src, flow, *a, **kw):
        out = orig_warp(src, flow, *a, **kw)
        try:
            fl = flow.detach().float()
            warps.append(dict(flow=fl.clone(),
                src_shape=tuple(src.shape), fl_shape=tuple(fl.shape),
                fl_abs=float(fl.abs().mean()), fl_max=float(fl.abs().max()),
                out=out.detach().float().clone()))
        except Exception:
            pass
        return out

    GF.flow_warp = spy_warp
    with torch.inference_mode():
        f01, f10 = m.rife(v0, v1, torch.full((1,), 0.5, device='cuda'))
        g01, g10 = m.rife(i0, i1, torch.full((1,), 0.5, device='cuda'))
        myw0 = orig_warp(v0, -tt * f01)
        myw1 = orig_warp(v1, -((1 - tt) * f10))
        myi0 = orig_warp(i0, -tt * g01)
        myi1 = orig_warp(i1, -((1 - tt) * g10))
        m.arm_flow_selfsup()
        warps.clear()
        calls.clear()
        m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
    GF.flow_warp = orig_warp
    m._maxy_fuse = orig_fuse

    mywv = 0.5 * (y_np(myw0[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                  + y_np(myw1[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()))
    mywi = 0.5 * (y_np(myi0[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                  + y_np(myi1[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()))

    print('frozen flows: |f01| %.3f  |f10| %.3f  |g01| %.3f  |g10| %.3f px'
          % tuple(float(x.abs().mean()) for x in (f01, f10, g01, g10)))
    print('\nmy wv: lap %.5f  mean %.4f | my wi: lap %.5f  mean %.4f'
          % (lap(mywv[y0:y0 + h, x0:x0 + w]).var(), mywv.mean(),
             lap(mywi[y0:y0 + h, x0:x0 + w]).var(), mywi.mean()))

    print('\n--- _maxy_fuse calls (%d)' % len(calls))
    for k, c in enumerate(calls):
        vl = y_np(c['v'][0].permute(1, 2, 0).cpu().numpy())
        il = y_np(c['i'][0].permute(1, 2, 0).cpu().numpy())
        print('  #%d v%s  vis: mean %.4f lap %.5f  |  ir: mean %.4f lap %.5f  | ncc vs my wv %.4f, vs my wi %.4f'
              % (k, c['vshape'], vl.mean(), lap(vl[y0:y0 + h, x0:x0 + w]).var(),
                 il.mean(), lap(il[y0:y0 + h, x0:x0 + w]).var(),
                 ncc(vl[y0:y0 + h, x0:x0 + w], mywv[y0:y0 + h, x0:x0 + w]),
                 ncc(il[y0:y0 + h, x0:x0 + w], mywi[y0:y0 + h, x0:x0 + w])))

    print('\n--- flow_warp calls (%d)' % len(warps))
    for k, wp in enumerate(warps[:14]):
        ol = y_np(wp['out'][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        print('  #%d src%s flow%s |flow| %.3f max %.2f | out mean %.4f lap %.5f'
              % (k, wp['src_shape'], wp['fl_shape'], wp['fl_abs'], wp['fl_max'],
                 ol.mean(), lap(ol[y0:y0 + h, x0:x0 + w]).var()))

    # the model warps the two endpoints with -(tau*f + r); subtract the frozen
    # part to read off the learned residual that breaks their registration
    d0, dn = warps[0]['flow'], warps[1]['flow']
    r0 = -d0 - tt * f01
    rn = -dn - (1 - tt) * f10
    r0 = 0.5 * (r0[:, :1] + r0[:, :1] * 0 + r0[:, :1])  # placeholder no-op
    r0 = -d0 - tt * f01
    rn = -dn - (1 - tt) * f10
    for nm, r in (('r0 (a0)', r0), ('rn (a1)', rn)):
        n = r.norm(dim=1)[0]
        print('%-9s median %.3f  p90 %.3f  max %.2f px'
              % (nm, float(n.median()), float(torch.quantile(n.flatten(), .9)), float(n.max())))
    dd = (r0 - rn).norm(dim=1)[0]
    print('|r0 - rn| median %.3f  p90 %.3f px   <- how far the two endpoints are '
          'pushed apart' % (float(dd.median()), float(torch.quantile(dd.flatten(), .9))))
    dc = dd[y0:y0 + h, x0:x0 + w]
    print('           in the text crop: median %.3f p90 %.3f px'
          % (float(dc.median()), float(torch.quantile(dc.flatten(), .9))))
    mag = (r0 + rn).norm(dim=1)[0]
    print('|r0 + rn| / 2 median %.3f px  (the part both endpoints share = a '
          'translation of the fused frame)' % float((mag / 2).median()))

    def best_shift(A, B, r=6):
        """subpixel shift of B that best matches A (A, B are 2-D luma crops)."""
        best, bs = (0, 0), -2
        H, W = A.shape
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                b = B[max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
                a = A[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
                c = ncc(a, b)
                if c > bs:
                    bs, best = c, (dy, dx)
        def refine(axis):
            d = best[axis]
            vals = []
            for k in (-1, 0, 1):
                dd = d + k
                if axis == 0:
                    b = B[max(0, dd):H + min(0, dd), :]
                    a = A[max(0, -dd):H - max(0, dd), :]
                else:
                    b = B[:, max(0, dd):W + min(0, dd)]
                    a = A[:, max(0, -dd):W - max(0, dd)]
                vals.append(ncc(a, b))
            den = vals[0] - 2 * vals[1] + vals[2]
            return d + (0.5 * (vals[0] - vals[2]) / den if abs(den) > 1e-9 else 0.0)
        return refine(0), refine(1), bs

    def cropped(wp):
        return y_np(wp['out'][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())[y0:y0 + h, x0:x0 + w]

    m0, m1 = cropped(warps[0]), cropped(warps[1])
    dy, dx, cc = best_shift(m0, m1)
    print('\nmodel w0 vs wn inside the crop: (dy,dx) = (%.2f, %.2f) px  ncc %.4f' % (dy, dx, cc))
    dy, dx, cc = best_shift(cropped(warps[0]), mywv[y0:y0 + h, x0:x0 + w])
    print('model w0 vs my w0:               (dy,dx) = (%.2f, %.2f) px  ncc %.4f' % (dy, dx, cc))
    dy, dx, cc = best_shift(cropped(warps[1]), mywv[y0:y0 + h, x0:x0 + w])
    print('model wn vs my wv:               (dy,dx) = (%.2f, %.2f) px  ncc %.4f' % (dy, dx, cc))

    # does any recorded warp output equal my w0 / w1?
    for k, wp in enumerate(warps[:14]):
        ol = y_np(wp['out'][0].permute(1, 2, 0).clamp(0, 1).cpu().numpy())
        c = ncc(ol[y0:y0 + h, x0:x0 + w], mywv[y0:y0 + h, x0:x0 + w])
        if c > 0.99:
            print('  #%d matches my wv (ncc %.4f)' % (k, c))


if __name__ == '__main__':
    main()
