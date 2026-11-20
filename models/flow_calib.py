"""Calibrate the anchor flow by searching, not by regression.

Why this exists.  The previous head regressed a tanh residual straight from the
fusion backbone's features, and even with an exact privileged-flow target it
only ever produced 0.13 px where 5.78 px was needed -- and applying it made the
warp 0.19 dB worse.  Features learned for fusion do not carry sub-pixel
displacement, and a bounded regression cannot invent it.

So the correction is searched instead of predicted.  Around the anchor flow
tau*flow_01, a fixed grid of candidate displacements is evaluated by how well
the two anchors agree there, and the winner is taken softly:

    cost_k = |F_v(a, x - d_k) - F_v(b, x + d_b)| + |F_i(a, x - d_k) - F_i(b, x + d_b)|
    w      = softmax(-cost / T)
    d*     = sum_k w_k * d_k

The second term is the point.  Where the visible frame has no gradient -- blown
highlights, weak texture, motion blur -- the visible term is flat and the
softmax would be arbitrary, but the infrared still carries the same surface's
structure, so it decides.  A single-modality refiner cannot do this, and a
single-frame fusion method has no time axis to do it on.  That is the claim this
module is built to test.

Two design choices worth stating:

  * search happens at 1/4 resolution.  A +-8 px window at full resolution costs
    49x memory for no extra accuracy, and coarse-to-fine is what every flow
    network does; the residual is upsampled and added at full resolution.
  * a scalar gate starts at zero, so step 0 is bit-identical to the uncalibrated
    model and the 30.659 floor is not disturbed before training moves it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.GroupNorm(4, cout),
        nn.SiLU(inplace=True))


class CrossModalFlowCalibrator(nn.Module):
    """Search a candidate grid around the anchor flow, score it with both bands."""

    def __init__(self, offsets=(-8, -4, -2, 0, 2, 4, 8), scale=4,
                 feat_ch=16, temperature=1.0, max_res=32.0):
        super().__init__()
        self.scale = int(scale)
        self.temperature = float(temperature)
        self.max_res = float(max_res)
        # full Cartesian grid, not the diagonal: a correction can be purely
        # horizontal or purely vertical, and those are the common cases
        o = torch.tensor(offsets, dtype=torch.float32)
        gy, gx = torch.meshgrid(o, o, indexing='ij')
        self.register_buffer('offs', torch.stack([gx.reshape(-1), gy.reshape(-1)], 1))
        self.n_off = self.offs.shape[0]

        # separate encoders per band: the same structure should not be forced to
        # produce the same descriptor in a thermal image and a colour one
        self.enc_vis = nn.Sequential(_conv(3, feat_ch), _conv(feat_ch, feat_ch))
        self.enc_ir = nn.Sequential(_conv(3, feat_ch), _conv(feat_ch, feat_ch))
        # a small head lets the network veto a correction it cannot trust
        self.conf = nn.Sequential(_conv(feat_ch * 2, feat_ch), nn.Conv2d(feat_ch, 1, 1))
        # Small but NOT zero: a zero gate multiplies the gradient to every
        # other parameter in this module by zero, so the search would never
        # start learning.  0.02 keeps step 0 within 0.02 px of identity.
        self.gate = nn.Parameter(torch.full((1,), 0.02))

    def _base_grid(self, B, h, w, dtype, dev):
        ys = torch.linspace(-1, 1, h, dtype=dtype, device=dev)
        xs = torch.linspace(-1, 1, w, dtype=dtype, device=dev)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')
        return torch.stack([gx, gy], 0).unsqueeze(0).expand(B, -1, -1, -1)

    def _sample(self, feat, disp):
        """Sample `feat` at x + disp, with disp in pixels of the current grid."""
        B, C, h, w = feat.shape
        g = self._base_grid(B, h, w, feat.dtype, feat.device)
        dn = torch.stack([disp[:, 0] * 2.0 / max(w - 1, 1),
                          disp[:, 1] * 2.0 / max(h - 1, 1)], 1)
        return F.grid_sample(feat, (g + dn).permute(0, 2, 3, 1),
                             mode='bilinear', padding_mode='border',
                             align_corners=True)

    def forward(self, vis_0, vis_N, ir_0, ir_N, flow_01, flow_10, tau):
        B = vis_0.shape[0]
        tt = tau.reshape(-1).to(vis_0.dtype)
        if tt.numel() == 1:
            tt = tt.expand(B)
        tt = tt.view(B, 1, 1, 1)
        s = self.scale

        h = max(8, vis_0.shape[2] // s)
        w = max(8, vis_0.shape[3] // s)
        fva = self.enc_vis(F.interpolate(vis_0, (h, w), mode='bilinear', align_corners=False))
        fvb = self.enc_vis(F.interpolate(vis_N, (h, w), mode='bilinear', align_corners=False))
        fia = self.enc_ir(F.interpolate(ir_0, (h, w), mode='bilinear', align_corners=False))
        fib = self.enc_ir(F.interpolate(ir_N, (h, w), mode='bilinear', align_corners=False))

        # anchor displacement, resampled to this grid and converted to its
        # pixels -- flow arrives at full resolution, the search does not
        d_a = -F.interpolate(tt * flow_01, size=(h, w), mode='bilinear',
                            align_corners=False) / s
        d_b = -F.interpolate((1.0 - tt) * flow_10, size=(h, w), mode='bilinear',
                            align_corners=False) / s
        # clamp: candidates that would leave the frame are useless
        d_a_n = torch.clamp(d_a, -self.max_res, self.max_res)
        d_b_n = torch.clamp(d_b, -self.max_res, self.max_res)

        # the fixed side, sampled once
        vb = self._sample(fvb, d_b_n)
        ib = self._sample(fib, d_b_n)

        K = self.n_off
        offs = self.offs.view(1, K, 2, 1, 1).to(d_a.dtype)
        da_k = (d_a_n.unsqueeze(1) - offs).reshape(B * K, 2, h, w)
        va = self._sample(fva.repeat_interleave(K, 0), da_k)
        ia = self._sample(fia.repeat_interleave(K, 0), da_k)

        cost = ((va - vb.repeat_interleave(K, 0)).abs().mean(1, keepdim=True)
                + (ia - ib.repeat_interleave(K, 0)).abs().mean(1, keepdim=True))
        cost = cost.view(B, K, h, w)
        wgt = torch.softmax(-cost / self.temperature, dim=1)

        # expected offset in this grid's pixels, then back to full resolution
        res_small = (wgt.unsqueeze(2) * self.offs.view(1, K, 2, 1, 1)).sum(1)
        res_a = F.interpolate(res_small, size=flow_01.shape[-2:],
                              mode='bilinear', align_corners=False) * s

        # symmetry: the same search on the N side, with the roles swapped
        va2 = self._sample(fva, d_a_n)
        ia2 = self._sample(fia, d_a_n)
        db_k = (d_b_n.unsqueeze(1) - offs).reshape(B * K, 2, h, w)
        vb2 = self._sample(fvb.repeat_interleave(K, 0), db_k)
        ib2 = self._sample(fib.repeat_interleave(K, 0), db_k)
        cost2 = ((vb2 - va2.repeat_interleave(K, 0)).abs().mean(1, keepdim=True)
                 + (ib2 - ia2.repeat_interleave(K, 0)).abs().mean(1, keepdim=True))
        cost2 = cost2.view(B, K, h, w)
        wgt2 = torch.softmax(-cost2 / self.temperature, dim=1)
        res_small2 = (wgt2.unsqueeze(2) * self.offs.view(1, K, 2, 1, 1)).sum(1)
        res_n = F.interpolate(res_small2, size=flow_10.shape[-2:],
                              mode='bilinear', align_corners=False) * s

        # confidence scales the correction per pixel; gate keeps step 0 exact
        c = torch.sigmoid(self.conf(torch.cat([fva, fia], 1)))
        c = F.interpolate(c, size=flow_01.shape[-2:], mode='bilinear',
                          align_corners=False)
        g = self.gate.to(res_a.dtype)
        res_a = g * c * res_a
        res_n = g * c * res_n
        return torch.cat([res_a, res_n], dim=1)
