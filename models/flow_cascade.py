"""Coarse-to-fine correction of the output's remaining displacement.

Why two stages, measured rather than assumed (`diag_rife_scale.py`, 15 clips,
binned by the size of the RIFE target):

    |target| bin   pixels   err before -> after warping by the target
    0.00-0.25      66.4%    0.0165 -> 0.0166   (no gain at all)
    0.25-0.50      14.7%    0.0094 -> 0.0093
    0.50-1.00       8.4%    0.0092 -> 0.0085
    1.00-2.00       5.5%    0.0146 -> 0.0113
    2.00-4.00       3.6%    0.0208 -> 0.0141
    4.00-inf        1.4%    0.0346 -> 0.0222   (largest gain per pixel)

About 98% of the removable error sits beyond 1 px, and the previous head was capped
at 1 px per component while emitting a median of 0.085 px.  Its per-bin
contribution was a flat -0.0001 in every bin: a uniform nudge, not a correction.
Coarse-to-fine at the *image* level does not help (RIFE at 1/2 is -0.015 dB, at
1/4 is -1.267), so the capture range of the estimator was never the problem --
the range of the correction was.

Stage A  a cost volume at 1/2 resolution, searching each modality SEPARATELY:
         9x9 integer grid of +-4 grid pixels, i.e. +-8 full pixels, scored with
         cross-modal normalised correlation and combined by soft-argmin, which
         gives sub-candidate positioning for free.

         One side at a time is not a detail, it is the whole thing.  A candidate
         added to BOTH sampling positions moves both samples together, so the
         cost is invariant to it: measured, pushing the A-side flow by 4 px moved
         the search output from -0.028 to -0.035 px.  That parameterisation has no
         gradient and is why the earlier flow_calib.py never learned.  With B
         fixed, the candidate changes the relative offset between the two samples
         and the minimum sits where the flow error is.

Stage B  the previous full-resolution head, +-1 px, applied after A.

They are summed and applied in one warp: two warps would resample the output twice
and lose exactly the high frequency this is trying to restore.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.residual_refine import ResidualFlowRefiner


class FlowCascade(nn.Module):
    def __init__(self, channels=16, scale=2, radius=4, temp=0.10,
                 fine_shift=1.0, hidden=32, agg=5):
        super().__init__()
        self.scale = int(scale)
        self.radius = int(radius)
        self.temp = float(temp)
        self.agg = int(agg)
        # Fixed features, not a learned encoder.  Measured: with a randomly
        # initialised encoder the cost surface is flat to within 0.001 and the
        # search returns the grid centre whatever the input is -- the module
        # cannot start learning, which is how the earlier flow_calib died.  With
        # [luma, laplacian] the well is 0.25 deep and the argmin tracks a 4 px
        # perturbation exactly, so the geometry works from step 0 and only the
        # +-1 px stage has to be trained.
        self.register_buffer('lap_k',
                             torch.tensor([[0., -1., 0.], [-1., 4., -1.],
                                           [0., -1., 0.]]).view(1, 1, 3, 3))
        r = torch.arange(-self.radius, self.radius + 1, dtype=torch.float32)
        gy, gx = torch.meshgrid(r, r, indexing='ij')
        self.register_buffer('offs', torch.stack([gx.reshape(-1), gy.reshape(-1)], 1))
        self.n_off = self.offs.shape[0]
        # NOT zero: a zero gate multiplies the gradient of every other parameter
        # in this stage by zero and the search never starts (measured twice).
        self.gate = nn.Parameter(torch.full((1,), 0.05))
        self.fine = ResidualFlowRefiner(hidden=hidden, max_shift=fine_shift)

    def _search(self, fa, fb, d_moving, d_fixed, base, h, w):
        """Nudge the moving side, with the fixed side sampled once.

        The costs are aggregated over a 5x5 window before the softmax.  Without
        that, per-pixel normalised correlation at this resolution is noise-
        dominated: measured on a pair with nothing to correct, the output already
        scattered from -1.0 to +1.0 px and 21% of pixels exceeded 1 px, while a
        deliberate 4 px error moved the median by only 0.06 px.  Aggregation is
        what makes the well deeper than the scatter.
        """
        fb_s = self._sample(fb, d_fixed, base, h, w)
        costs = []
        for k in range(self.n_off):
            off = self.offs[k].view(1, 2, 1, 1)
            fa_k = self._sample(fa, d_moving - off, base, h, w)
            costs.append(-(fa_k * fb_s).sum(1, True))
        cost = torch.cat(costs, 1)
        k = self.agg
        cost = F.avg_pool2d(F.pad(cost, (k // 2,) * 4, mode='replicate'),
                            k, 1, 0)
        wt = torch.softmax(cost / self.temp, dim=1)
        c = (wt.unsqueeze(2) * self.offs.view(1, self.n_off, 2, 1, 1)).sum(1)
        return c, cost[:, 0:1]

    @staticmethod
    def _sample(f, disp, base, h, w):
        n = torch.stack([disp[:, 0] * 2.0 / max(w - 1, 1),
                         disp[:, 1] * 2.0 / max(h - 1, 1)], 1)
        return F.grid_sample(f, (base + n).permute(0, 2, 3, 1), mode='bilinear',
                             padding_mode='border', align_corners=True)

    def coarse(self, vis_a, vis_b, ir_a, ir_b, flow_01, flow_10, tau):
        s = self.scale
        h, w = vis_a.shape[-2] // s, vis_a.shape[-1] // s
        small = lambda x: F.interpolate(x, size=(h, w), mode='bilinear',
                                        align_corners=False)
        def feat(x):
            g = small(0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
            hp = F.conv2d(g, self.lap_k.to(g.dtype), padding=1)
            return F.normalize(torch.cat([g - g.mean(), hp * 4.0], 1), dim=1)

        fv_a, fv_b = feat(vis_a), feat(vis_b)
        fi_a, fi_b = feat(ir_a), feat(ir_b)

        tt = tau if torch.is_tensor(tau) else torch.as_tensor(tau, device=vis_a.device)
        while tt.dim() < 4:
            tt = tt.unsqueeze(0)
        # sampling position is x - (D + c), so the base term is -D/s and a
        # positive candidate enters as -c on the moving side
        d_a = -F.interpolate(tt * flow_01, size=(h, w), mode='bilinear',
                             align_corners=False) / s
        d_b = -F.interpolate((1.0 - tt) * flow_10, size=(h, w), mode='bilinear',
                             align_corners=False) / s
        ys = torch.linspace(-1, 1, h, device=vis_a.device, dtype=d_a.dtype)
        xs = torch.linspace(-1, 1, w, device=vis_a.device, dtype=d_a.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        base = torch.stack([gx, gy], 0).unsqueeze(0)

        # A moves, B fixed; then B moves, A fixed.  Two corrections, one per
        # modality, because the fused pixel takes whichever wins and each has to
        # be corrected on its own evidence.
        ca_v, _ = self._search(fv_a, fv_b, d_a, d_b, base, h, w)
        ca_i, _ = self._search(fi_a, fi_b, d_a, d_b, base, h, w)
        ca = 0.5 * (ca_v + ca_i)
        cb_v, _ = self._search(fv_b, fv_a, d_b, d_a, base, h, w)
        cb_i, _ = self._search(fi_b, fi_a, d_b, d_a, base, h, w)
        cb = 0.5 * (cb_v + cb_i)

        up = lambda x: F.interpolate(x, size=(h * s, w * s), mode='bilinear',
                                     align_corners=False) * s
        return self.gate * up(ca), self.gate * up(cb)

    def forward(self, out, w0, wn, vis_a, vis_b, ir_a, ir_b, flow_01, flow_10,
                tau, selector):
        """selector: 1 where the visible anchor wins the max-Y rule."""
        d_a, d_b = self.coarse(vis_a, vis_b, ir_a, ir_b, flow_01, flow_10, tau)
        # the output pixel was built from whichever modality won there, so the
        # displacement it owes is that modality's correction
        d_c = selector * d_a + (1.0 - selector) * d_b
        d_f = self.fine(out, w0, wn).to(out.dtype)
        return d_c + d_f, d_c, d_f
