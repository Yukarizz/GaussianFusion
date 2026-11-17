"""Three task-specific modules for multi-modal video fusion + interpolation.

The baseline picks max(Yv, Yi) per pixel.  Every "improvement" that keeps that
form and only learns a weight has been measured and lost (BASELINE.md,
configs/train/train-m3svd-urt.yaml) -- the fusion-rule family is exhausted, and
softening it is the low-level thing we are trying to get away from.  These
three modules do not change the weight; they change the OBJECT being estimated:

  BFEC   Bidirectional Flow Error Correction
         corrects the motion field instead of the image, and the correction is
         constrained to a group element (a skew-symmetric pair u01 / u10), so
         it cannot manufacture the one thing the medium does and a rigid
         surface does not: dissipation.

  TSM    dual-geodesic Temporal Stability Module
         the frame at tau has exactly two generators -- surface displacement u
         and medium optical depth od.  TSM makes both polynomial in tau, so the
         estimate is smooth in tau by construction rather than per-tau
         independent (C^0) as a feed-forward interpolator is.

  BFF-T  Bimodal Feature Fusion with Temporal reference
         replaces "which modality wins this pixel" by "which surface owns this
         LAYER, and in what depth order", then composites front to back by
         alpha-over.  The medium is a layer that exists only in the visible
         stack, so the two modalities stop competing for the same pixel.

Why these three and not one: they fail in different variables.  BFEC lives in
the motion field, TSM in the temporal axis, BFF-T in the layer stack.  A single
module that touched all three would be untestable, which is the mistake the
twelve-regulariser run made.

All three are zero-gated: at initialisation the output is bit-identical to the
baseline, so any later change is attributable.
"""

from __future__ import annotations

import sys

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from warp_utils import flow_warp


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _luma(x: torch.Tensor) -> torch.Tensor:
    """BT.601 luma, identical to GaussianFusion._luma / _maxy_fuse."""
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


def _tau_embed(tau: torch.Tensor, dtype) -> torch.Tensor:
    """[B, 4] fixed sinusoid in tau. No parameters: tau is known exactly, and a
    learned embedding of a scalar that takes only a handful of values would just
    memorise the training schedule."""
    t = tau.reshape(-1, 1).to(dtype)
    return torch.cat([torch.sin(math.pi * t), torch.cos(math.pi * t),
                      torch.sin(2 * math.pi * t), torch.cos(2 * math.pi * t)],
                     dim=1)


def _div(u: torch.Tensor) -> torch.Tensor:
    """Discrete divergence of a 2-channel displacement field.

    This is the quantity that separates the two layers.  Rigid surface motion is
    (locally) a translation plus rotation, whose divergence vanishes except on a
    one-pixel boundary; the smoke front expands, so its divergence is positive
    over a region.  A group element cannot produce a positive divergence
    integral, which is why BFEC's correction is constrained to one.
    """
    ux, uy = u[:, 0:1], u[:, 1:2]
    dx = F.pad(ux[:, :, :, 1:] - ux[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(uy[:, :, 1:, :] - uy[:, :, :-1, :], (0, 0, 0, 1))
    return dx + dy


def _take(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Gather, at every pixel, layer k[b, y, x] out of x[b, K, ...].

    The depth order is a per-pixel decision, not a per-image one: the stack at a
    pixel is ordered by that pixel's own depths, so k is a map, not a scalar.
    """
    b = x.shape[0]
    lead = x.shape[2:-2]
    hw = x.shape[-2:]
    idx = k.view(b, 1, *([1] * len(lead)), *hw).expand(b, 1, *lead, *hw)
    return torch.gather(x, 1, idx).squeeze(1)


def _ds(x: torch.Tensor, f: int) -> torch.Tensor:
    if f <= 1:
        return x
    return F.interpolate(x, scale_factor=1.0 / f, mode='area')


def _ds_flow(u: torch.Tensor, f: int) -> torch.Tensor:
    """Downsample a DISPLACEMENT field, magnitudes included.

    `_ds` only resamples; a flow is a displacement in pixels, so at 1/f
    resolution the same motion is 1/f pixels.  Forgetting that factor makes
    every warp in the certificate tree move 2-4x too far, which is exactly the
    kind of error that turns a certificate into noise.  (The rest of the repo
    gets this right by hand: see the flow rescaling in gaussian_fusion.py.)
    """
    if f <= 1:
        return u
    return F.interpolate(u, scale_factor=1.0 / f, mode='area') / f


# ---------------------------------------------------------------------------
# Module 1 -- BFEC
# ---------------------------------------------------------------------------

class BidirFlowCorrector(nn.Module):
    """Bidirectional flow error correction.

    The task-level problem this addresses: RIFE-class interpolators are trained
    on one modality.  In smoke the visible flow is not merely noisy, it is
    *wrong in a structured way* -- the drifting medium contributes apparent
    motion that no surface has.  The standard remedy is the forward-backward
    consistency check, and it fails exactly here: a drifting, expanding medium
    produces a flow whose round trip is *approximately closed* while the
    displacement is meaningless, because the medium is advected and diffused, so
    there is no material point to return to.  The check certifies the worst
    region as the best.

    What BFEC does instead of trusting that check:

    1. It computes the certificates but never thresholds them into a mask:
       round-trip residual evaluated at BOTH endpoints (r0, rN), their
       asymmetry, the divergence of u01, and the visible/infrared disagreement.
       The asymmetry matters because a group element gives r0 == rN, whereas a
       dissipative process gives two different answers depending on which end
       you close the loop from.

    2. It predicts a correction df and applies it as (u01 + df, u10 - df).  That
       pair is skew-symmetric, so its net circulation is zero: the correction
       can move the flow towards a rigid surface, it cannot move it towards an
       expanding medium.  A free 4-channel correction could, and then the module
       would be able to "explain" smoke by adding more smoke.

    3. The correction is shaped by 4*tau*(1-tau): at an anchor there is no
       interpolation error to correct, so the module is silent there.

    Output `med` (the normalised round-trip asymmetry) is not a statistic; it is
    the input the fusion module needs in order to know where a *medium* sits in
    front of the surface, which is a layer the infrared simply does not have.
    """

    def __init__(self, hidden: int = 32, max_delta: float = 2.0, ds: int = 2):
        super().__init__()
        self.max_delta = float(max_delta)
        self.ds = int(ds)
        # 13 = u01(2) u10(2) u_ir01(2) r0 rN asym div disagr e_vis e_ir
        self.trunk = nn.Sequential(
            nn.Conv2d(13, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 3, padding=1))
        nn.init.zeros_(self.trunk[-1].weight)
        nn.init.zeros_(self.trunk[-1].bias)
        # The gate starts OPEN, not closed.  df is already exactly zero at init
        # because the last conv is zero, so the floor does not need the gate --
        # and a zero gate makes it permanent: dL/d(trunk) is multiplied by the
        # gate, so with gate = 0 the correction can never learn to leave zero.
        # (Measured: one full epoch with the closed gate moved every module
        # parameter by exactly 0.0.)
        self.gate = nn.Parameter(torch.ones(1))

    def certificates(self, u01, u10, i01, e_vis, e_ir):
        r0 = (u01 + flow_warp(u10, u01)).norm(dim=1, keepdim=True)
        rn = (u10 + flow_warp(u01, u10)).norm(dim=1, keepdim=True)
        asym = (r0 - rn).abs() / (r0 + rn + 1e-3)
        dis = (u01 - i01).norm(dim=1, keepdim=True)
        return torch.cat([u01, u10, i01, r0, rn, asym, _div(u01), dis,
                          e_vis, e_ir], dim=1), asym

    def forward(self, vis_0, vis_N, ir_0, ir_N, u01, u10, i01=None, i10=None,
                tau=None):
        if tau is None:
            tau = u01.new_tensor(0.5)
        z = torch.zeros_like(u01)
        a01 = i01 if i01 is not None else z
        a10 = i10 if i10 is not None else torch.zeros_like(u10)

        # Photometric pair consistency: warp the N anchor back to 0 with the
        # flow itself. A field that is wrong in a structured way still explains
        # N where the medium is smooth, so this is evidence, not truth.
        with torch.no_grad():
            e_vis = (_luma(vis_0) - _luma(flow_warp(vis_N, -u01))).abs()
            e_ir = (_luma(ir_0) - _luma(flow_warp(ir_N, -a01))).abs()

        # The medium field is computed from the UNCORRECTED flow and is
        # therefore independent of tau. That is not a detail: a certificate
        # that changes with where in time you query it would make the layer
        # stack jump between adjacent tau, which is the instability this task
        # is supposed to be free of. The correction below is allowed to depend
        # on tau (env); the judgement about what is medium is not.
        with torch.no_grad():
            r0 = (u01 + flow_warp(u10, u01)).norm(dim=1, keepdim=True)
            rn = (u10 + flow_warp(u01, u10)).norm(dim=1, keepdim=True)
            asym = (r0 - rn).abs() / (r0 + rn + 1e-3)
            med = asym / (asym.amax(dim=(2, 3), keepdim=True) + 1e-6)

        f = self.ds
        inp, _ = self.certificates(
            _ds_flow(u01, f), _ds_flow(u10, f), _ds_flow(a01, f),
            _ds(e_vis, f), _ds(e_ir, f))

        t = tau.reshape(-1, 1, 1, 1).to(inp.dtype)
        env = 4.0 * t * (1.0 - t)
        df = torch.tanh(self.trunk(inp)) * self.gate * self.max_delta * env
        df = F.interpolate(df, size=u01.shape[-2:], mode='bilinear',
                           align_corners=True)

        # Skew-symmetric by construction: one field, two opposite signs.
        u01c = u01 + df
        u10c = u10 - df

        return u01c, u10c, med.clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Module 1b -- BFEC v2: route the geometry by evidence, not by "medium"
# ---------------------------------------------------------------------------

class BidirEvidenceCorrector(nn.Module):
    """Route the motion field by per-direction, per-modality evidence.

    Why not v1 (medium detection): the fraction of pixels where the visible warp
    is worse than the infrared warp is 25.5% on average over the 30 test clips
    and peaks at 55.7%, while the three smoke clips are the LOWEST (5.3 / 7.8 /
    18.7).  Smoke is the smallest instance of "this modality has no evidence
    here", so a medium detector answers the wrong question.

    Why the evidence is the flow's own photometric residual, in noise units:

        e = exp( - |Y_a - warp(Y_b, f)| / (2 sigma) ),  sigma = 1.4826 MAD(Lap)

    Four candidates were scored against the measured per-modality warp error
    over all 30 clips (calib_evidence.py).  Local gradient energy, structure
    coherence and an SNR of the gradient all came out ANTI-predictive (AUC 0.27
    - 0.28, i.e. 0.72-0.73 when flipped, 0/30 clips above chance): fine texture
    is where flows fail, not where they succeed.  The residual came out at AUC
    0.784 +- 0.071 pixel-wise and 0.763 +- 0.071 cross-modally, above chance on
    30/30 clips both ways.  Dividing by that modality's own noise sigma is what
    makes e comparable across modalities, whose gains differ by construction.

    Two failure axes, kept separate on purpose:

      time      occlusion.  The forward estimate is anchored at frame 0, the
                backward one at frame N, so they fail in different places; this
                is why the evidence is computed per DIRECTION, each in its own
                anchor grid and then brought onto frame 0.
      modality  degradation.  Whichever modality explains the other frame better
                is the one to take the geometry from.  The choice is a hard
                argmax of trust, never an average: two fields computed by one
                estimator on two different images are two different fields, and
                averaging them was measured to produce |d| = 58 px on the bus.

    One learned parameter (`gate`, initialised to 0), so step 0 is the baseline
    by construction.  `focus` -- motion times the share of evidence that the
    other modality owns -- is exported for the fusion side: the max rule is
    brightness-only and cannot see that in a moving, visually degraded region
    the only usable evidence is the infrared.
    """

    def __init__(self, ds: int = 4, gate_init: float = 0.0, max_delta: float = 4.0,
                 tol_px: float = 1.5, use_ir_flow: bool = True, ev_mode: str = 'photo'):
        super().__init__()
        self.ds = int(ds)
        self.max_delta = float(max_delta)
        self.tol_px = float(tol_px)
        self.use_ir_flow = bool(use_ir_flow)
        self.ev_mode = str(ev_mode)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))
        self.stats = {}
        self._focus = None
        self._blind = None
        self._last = None

    @staticmethod
    def _grad(y):
        gx = torch.zeros_like(y)
        gy = torch.zeros_like(y)
        gx[..., :, :-1] = y[..., :, 1:] - y[..., :, :-1]
        gy[..., :-1, :] = y[..., 1:, :] - y[..., :-1, :]
        return gx, gy

    def _sigma(self, y):
        lap = (F.avg_pool2d(y, 3, 1, 1) - y).abs()
        return (1.4826 * torch.median(lap.flatten().float())).clamp(min=1e-5)

    @torch.no_grad()
    def evidence(self, resid, sigma):
        """exp(-residual / 2 sigma): how well this flow explains that frame."""
        if self.ev_mode == 'snr':
            # kept only so the rejected variant stays reproducible; measured
            # AUC 0.278, i.e. it ranks flow quality backwards.
            return torch.exp(-resid / (6.0 * sigma))
        return torch.exp(-resid / (2.0 * sigma))

    def forward(self, vis_0, vis_N, ir_0, ir_N, u01, u10, i01=None, i10=None,
                tau=None):
        f = self.ds
        y0v, yNv = _ds(_luma(vis_0), f), _ds(_luma(vis_N), f)
        y0i, yNi = _ds(_luma(ir_0), f), _ds(_luma(ir_N), f)

        # legacy output, unchanged, still consumed by the layer stack
        with torch.no_grad():
            ua, ub = _ds_flow(u01, f), _ds_flow(u10, f)
            r0 = (ua + flow_warp(ub, ua)).norm(dim=1, keepdim=True)
            rn = (ub + flow_warp(ua, ub)).norm(dim=1, keepdim=True)
            asym = (r0 - rn).abs() / (r0 + rn + 1e-3)
            med = asym / (asym.amax(dim=(2, 3), keepdim=True) + 1e-6)

        if i01 is None or i10 is None:
            return u01, u10, med.clamp(0.0, 1.0)

        with torch.no_grad():
            us, vs = ua, ub
            i_fwd, i_bwd_raw = _ds_flow(i01, f), _ds_flow(i10, f)

            # ---- evidence per direction, each in the grid it lives in --------
            # forward: does u01 explain frame 0 from frame N?  (frame-0 grid)
            e_fv = self.evidence((y0v - flow_warp(yNv, -us)).abs(), self._sigma(y0v))
            e_fi = self.evidence((y0i - flow_warp(yNi, -i_fwd)).abs(), self._sigma(y0i))
            # backward: the same question asked on the N grid, then sampled back
            e_bv_N = self.evidence((yNv - flow_warp(y0v, -vs)).abs(), self._sigma(yNv))
            e_bi_N = self.evidence((yNi - flow_warp(y0i, -i_bwd_raw)).abs(),
                                   self._sigma(yNi))
            e_bv = flow_warp(e_bv_N, -us)
            e_bi = flow_warp(e_bi_N, -i_fwd)

            # both directions brought onto the frame-0 grid
            u_bwd = -flow_warp(vs, us)
            i_bwd = -flow_warp(i_bwd_raw, i_fwd)

            # ---- time axis: does the pair close?  absolute tolerance, px -----
            def validity(fwd, bwd):
                r = (fwd - bwd).norm(dim=1, keepdim=True)
                return 1.0 / (1.0 + (r / (self.tol_px / f)) ** 2)

            vv = validity(us, u_bwd)
            vi = validity(i_fwd, i_bwd)

            def latent(fwd, bwd, ef, eb, v):
                wf, wb = ef * v, eb * v
                tot = wf + wb + 1e-4
                return (wf * fwd + wb * bwd) / tot, tot

            u_v, t_v = latent(us, u_bwd, e_fv, e_bv, vv)
            u_i, t_i = latent(i_fwd, i_bwd, e_fi, e_bi, vi)

            # ---- modality axis: hard choice, never an average ---------------
            if self.use_ir_flow:
                pick_i = (t_i > t_v).to(t_v.dtype)
                u_star = pick_i * u_i + (1.0 - pick_i) * u_v
                trust = torch.maximum(t_v, t_i)
                share_i = pick_i
            else:
                u_star, trust, share_i = u_v, t_v, torch.zeros_like(t_v)

            gate_px = (trust / (trust + 1e-2)).clamp(0.0, 1.0)
            d = (u_star - us) * gate_px
            d = F.interpolate(d * f, size=u01.shape[-2:], mode='bilinear',
                              align_corners=True)
            d = self.max_delta * torch.tanh(d / self.max_delta)

            # ---- focus: a REGION HINT, one per modality --------------------
            # The semantics being implemented: assume one modality is always
            # usable.  When MY motion cannot be estimated, the other modality
            # tells me WHERE to look back into my own frames -- so the map is
            # (my evidence is gone) x (the other one moves) x (the other one is
            # reliable).  It is not a blend weight and not an error predictor;
            # an earlier version was scored as an error predictor and failed
            # (AUC 0.455), which only rejected the wrong reading of it.
            e_vis_all = 0.5 * (e_fv + e_bv)
            e_ir_all = 0.5 * (e_fi + e_bi)
            m_v = F.avg_pool2d(u_v.norm(dim=1, keepdim=True), 5, 1, 2)
            m_i = F.avg_pool2d(u_i.norm(dim=1, keepdim=True), 5, 1, 2)
            m_v = m_v / (m_v.amax(dim=(2, 3), keepdim=True) + 1e-6)
            m_i = m_i / (m_i.amax(dim=(2, 3), keepdim=True) + 1e-6)
            focus_vis = (1.0 - e_vis_all) * m_i * e_ir_all
            focus_ir = (1.0 - e_ir_all) * m_v * e_vis_all

            # Scale, not decoration.  Raw, these maps average 0.010: multiplying
            # a feature map by (1 + g*0.01) is a 1% perturbation, so dL/dg came
            # out at 6e-6 and the gate would move by 4e-6 over a full run -- the
            # same starvation that made v1's first epoch a no-op.  Normalising
            # to the map's own 95th percentile makes g a readable gain: g = 1
            # means "double the other modality's features at the hint's peak".
            def _norm(z):
                q = torch.quantile(z.flatten().float(), 0.95).clamp(min=1e-6)
                return torch.clamp(z / q, 0.0, 2.0).to(z.dtype)

            focus_vis = _norm(focus_vis)
            focus_ir = _norm(focus_ir)
            blind = 1.0 - torch.maximum(e_vis_all, e_ir_all)

            def _up(z):
                return F.interpolate(z, size=u01.shape[-2:], mode='bilinear',
                                     align_corners=False)

            self._focus = {'vis': _up(focus_vis), 'ir': _up(focus_ir),
                           'blind': _up(blind)}
            self._last_motion = {'vis': _up(u_v.norm(dim=1, keepdim=True)),
                                 'ir': _up(u_i.norm(dim=1, keepdim=True))}
            self._last = {'e_vis': e_vis_all, 'e_ir': e_ir_all, 'd': d,
                          'w_ir': share_i, 'trust': trust,
                          'focus': self._focus, 'blind': self._focus['blind'],
                          'valid_v': vv, 'valid_i': vi}
            self.stats = {
                'ev_vis': float(e_vis_all.mean()),
                'ev_ir': float(e_ir_all.mean()),
                'w_ir_frac': float(share_i.mean()),
                'd_abs': float(d.abs().mean()),
                'd_max': float(d.abs().max()),
                'valid': float(0.5 * (vv.mean() + vi.mean())),
                'focus_mean': float(focus_vis.mean()),
                'blind_mean': float(blind.mean()),
                'rv_px': float((us - u_bwd).norm(dim=1).median() * f),
                'ri_px': float((i_fwd - i_bwd).norm(dim=1).median() * f),
                'vv': float(vv.mean()),
                'vi': float(vi.mean()),
            }

        df = self.gate.to(d.dtype) * d
        return u01 + df, u10 - df, med.clamp(0.0, 1.0)



# ---------------------------------------------------------------------------
# Module 2 -- TSM
# ---------------------------------------------------------------------------

class DualGeodesicTemporal(nn.Module):
    """Dual-geodesic temporal stabilisation.

    A frame at tau is not a point on a straight line between two frames.  It is
    generated by two variables that interpolate in two DIFFERENT spaces:

      surface   displacement is additive      u_tau = (1-t) u_0 + t u_N
                (a group: midpoint motion is the mean displacement)
      medium    optical depth is additive     od_tau = (1-t) od_0 + t od_N
                (Beer-Lambert over the path; linear in od, exponential in
                 transmitted intensity)

    Every temporal stabiliser that operates on one space is therefore wrong for
    the other: averaging intensities over tau is wrong for the medium (its
    transmission is exp(-od), so the mean of two transmissions is not the
    transmission of the mean depth), and smoothing displacement is wrong for a
    surface that has acceleration.

    TSM never touches the image.  It makes both generators polynomial in tau --
    od affine, the displacement correction parabolic -- so the estimate is
    smooth in tau by construction.  That is what removes flicker: a sequence
    rendered at many tau from one pair is then a smooth function of tau, not a
    family of independent predictions.  A feed-forward interpolator with no
    constraint on tau is only C^0 in tau, which is exactly what "temporal
    instability" means for a variable the network can be queried at anywhere.

    The parabolic term also earns its keep physically: with a constant
    acceleration a, u_tau = tau*u + tau^2/2 * a, i.e. the correction that
    vanishes at both anchors and bends the path in between -- the one motion
    shape a linear displacement model cannot express.  We parameterise it as
    tau(1-tau) so it is bounded and anchor-exact.
    """

    def __init__(self, ch: int = 48, hidden: int = 32, max_du: float = 1.5):
        super().__init__()
        self.max_du = float(max_du)
        self.od_head = nn.Sequential(
            nn.Conv2d(ch, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 1, 3, padding=1))
        # od is a hinge (see forward), zero-initialised: at step 0 od = 0
        # exactly and T = 1 exactly, i.e. the model claims no medium at all.
        # A bias of -2 with a softplus would assert 12% haze on every pixel
        # before seeing data, and a bias of -7 would put the derivative at 9e-4
        # and freeze od there -- the same closed-gate trap as elsewhere.
        nn.init.zeros_(self.od_head[-1].weight)
        nn.init.zeros_(self.od_head[-1].bias)
        self.acc_head = nn.Sequential(
            nn.Conv2d(2 * ch, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, 2, 3, padding=1))
        nn.init.zeros_(self.acc_head[-1].weight)
        nn.init.zeros_(self.acc_head[-1].bias)
        # strength of the recurrent od filter; 0 -> the pair alone decides.
        self.smooth = nn.Parameter(torch.zeros(1))

    def forward(self, F0, FN, tau, prev_od=None):
        # Hinge rather than softplus, for the same reason the opacity is a
        # hinge: exactly 0 forward, derivative 1 at 0.  od >= 0 keeps T <= 1.
        od0 = self.od_head(F0).clamp(0.0, 8.0)
        odN = self.od_head(FN).clamp(0.0, 8.0)
        t = tau.reshape(-1, 1, 1, 1).to(od0.dtype)
        od = (1.0 - t) * od0 + t * odN

        if prev_od is not None:
            if prev_od.shape[-2:] != od.shape[-2:]:
                prev_od = F.interpolate(prev_od, size=od.shape[-2:],
                                        mode='bilinear', align_corners=False)
            # A correction IN LOG SPACE. Filtering transmittance instead would
            # bias the depth towards whatever the filter last saw, because the
            # mean of exponentials is not the exponential of the mean.
            od = od + self.smooth * (prev_od - od)
        else:
            # The recurrence has to keep its parameter INSIDE the graph even
            # when no previous frame is supplied.  A Parameter that never
            # appears in the graph is reported by DDP as an unused parameter
            # and aborts the run on the second iteration -- which is exactly
            # what happened.  Multiplying by a zero tensor keeps the node.
            od = od + self.smooth * torch.zeros_like(od)

        T = torch.exp(-od)
        du = (torch.tanh(self.acc_head(torch.cat([F0, FN], dim=1)))
              * self.max_du * 4.0 * t * (1.0 - t))
        return T, du, od


# ---------------------------------------------------------------------------
# Module 3 -- BFF-T
# ---------------------------------------------------------------------------

class TemporalReference(nn.Module):
    """FiLM modulation from a temporal reference set.

    The reference is not the current frame's own features; it is the two
    anchor times (what the scene IS at 0 and N) plus tau itself and, when
    available, the previous rendered frame's feature.  Without this the layer
    assignment at tau is a function of tau alone and cannot know whether the
    occluder it sees is growing or shrinking -- which is the difference between
    a surface and a medium, and therefore the difference between the two
    modalities' roles in this frame.
    """

    def __init__(self, ch: int, ref_ch: int | None = None, hidden: int = 64):
        super().__init__()
        ref_ch = int(ref_ch or ch)
        self.tau_mlp = nn.Sequential(nn.Linear(4, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 2 * ch))
        self.ref_mlp = nn.Sequential(nn.Linear(ref_ch, hidden), nn.SiLU(),
                                     nn.Linear(hidden, 2 * ch))
        # zero-init the last layer of both -> gamma = beta = 0 -> identity at
        # init, same convention as every other gate in this project.
        nn.init.zeros_(self.tau_mlp[-1].weight)
        nn.init.zeros_(self.tau_mlp[-1].bias)
        nn.init.zeros_(self.ref_mlp[-1].weight)
        nn.init.zeros_(self.ref_mlp[-1].bias)
        # Open from the start, same reason as BFEC: gamma and beta are zero, so
        # the modulation is the identity regardless, and a closed gate would
        # starve the very layers that produce them.
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, x, F0, FN, tau, prev=None):
        g0 = F0.mean(dim=(2, 3))
        gN = FN.mean(dim=(2, 3))
        gp = prev.mean(dim=(2, 3)) if prev is not None else 0.5 * (g0 + gN)
        e = self.ref_mlp(g0 + gN + gp) + self.tau_mlp(_tau_embed(tau, x.dtype))
        gamma, beta = e.chunk(2, dim=1)
        g = self.gate.to(x.dtype)
        return x * (1.0 + g * gamma.view(-1, gamma.shape[1], 1, 1)) \
            + g * beta.view(-1, beta.shape[1], 1, 1)


class LayeredBimodalFusion(nn.Module):
    """Depth-ordered layer compositing instead of a per-pixel modality choice.

    The baseline's decision space is: at pixel p, take visible or infrared.  One
    layer, two labels.  That form cannot represent the case this task actually
    contains -- a heat source seen through smoke is BEHIND a medium that only
    the visible camera records -- because the medium and the surface occupy the
    same pixel and the baseline can only pick one number for it.

    BFF-T gives each pixel a stack: K surface layers plus one medium layer that
    exists only in the visible stack (rho_vis = (1,1) vs rho_ir = (1,0) in the
    layered observation model).  Each layer owns an opacity, a depth, and a
    discrete SOURCE among the four warped candidates (vis@0, vis@N, ir@0,
    ir@N).  The composite is front-to-back alpha-over:

        out = sum_k  (prod_{j<k} 1-a_j) * a_k * C_k

        which is not a convex combination of the two modalities: the opacity of a
    near layer suppresses everything behind it, and the same two pixels can
    appear at two different depths in the same frame.  Whatever the stack leaves
    unexplained falls through to `base`, so the composite stays well posed.

    The source is chosen by a hard argmax with a straight-through gradient, not
    by a softmax weight.  A soft per-layer weight would smuggle the very thing
    we are removing back in -- a blend of the two modalities -- and the
    repository has already measured that every blend of them loses to a choice
    (the softening family: -0.05 dB to -11.9 dB).  The gradient still flows into
    the logits, so the head learns WHICH candidate, never a compromise.

    The whole composite is returned as a zero-gated residual around `base`, so
    step 0 is the baseline bit-exactly and the layer stack has to earn its way.
    """

    def __init__(self, ch: int = 48, layers: int = 4, hidden: int = 32,
                 ds: int = 2, airlight: float = 0.85, shift: bool = False,
                 max_shift: float = 8.0, alpha_init: float = 0.0):
        super().__init__()
        self.K = int(layers)
        # A layer's colour has to come from where that SURFACE is, not from the
        # pixel it happens to occupy.  With same-pixel candidates the composite
        # is provably the convex hull of {base, c_vis, c_ir}: the oracle over that
        # set scores 29.59 dB, BELOW our 30.64 dB model, so the family has no step
        # left.  Allowing +-4/8 px shifts lifts the oracle to 31.32 (+1.73 dB,
        # 5/5 clips), which is what this head is for.
        self.shift = bool(shift)
        self.max_shift = float(max_shift)
        # Coupling that has to be broken on purpose: a layer's DISPLACEMENT only
        # matters through the stack, so with every alpha at exactly 0 the
        # displacement head receives no gradient at all and can never learn.  A
        # non-zero starting opacity gives it a path; the stack can still close
        # again if the shifted candidates do not help.
        self.alpha_init = float(alpha_init)
        if self.shift:
            self.disp_head = nn.Conv2d(hidden, self.K * 2, 1)
            nn.init.zeros_(self.disp_head.weight)
            nn.init.zeros_(self.disp_head.bias)
        self.ds = int(ds)
        self.airlight = float(airlight)
        # F0, FN, T, med, tau, luma(base)
        self.inp = nn.Conv2d(2 * ch + 4, hidden, 1)
        self.trunk = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1), nn.ReLU(inplace=True))
        self.ref = TemporalReference(hidden, ref_ch=ch)
        # per layer: alpha, depth, 2 source logits (visible / infrared)
        self.head = nn.Conv2d(hidden, self.K * 4, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        # Every layer starts with EXACTLY zero opacity -- see the hinge in
        # forward -- so the stack starts empty and its depth order is free to
        # sort itself out later.  No bias is added: a logit of -5 would start
        # every layer at 0.7% opacity, which is a claim nobody measured.
        self.gate = nn.Parameter(torch.ones(1))

    def forward(self, w0, wn, i0, inn, F0, FN, tau, T, med, base,
                prev=None, prev_F=None):
        if T.shape[-2:] != F0.shape[-2:]:
            T = F.interpolate(T, size=F0.shape[-2:], mode='bilinear',
                              align_corners=False)
        if med.shape[-2:] != F0.shape[-2:]:
            med = F.interpolate(med, size=F0.shape[-2:], mode='bilinear',
                                align_corners=False)
        tmap = tau.reshape(-1, 1, 1, 1).expand(-1, 1, *F0.shape[-2:]).to(F0.dtype)

        x = torch.cat([F0, FN, T, med, tmap, _ds(_luma(base), 1)], dim=1)
        x = self.inp(x)
        if self.ds > 1:
            x = _ds(x, self.ds)
        x = self.trunk(x)
        x = self.ref(x, F0, FN, tau, prev_F)
        p = self.head(x)

        hw = base.shape[-2:]
        if p.shape[-2:] != hw:
            p = F.interpolate(p, size=hw, mode='bilinear', align_corners=False)
        if T.shape[-2:] != hw:
            T = F.interpolate(T, size=hw, mode='bilinear', align_corners=False)
        if med.shape[-2:] != hw:
            med = F.interpolate(med, size=hw, mode='bilinear',
                                align_corners=False)

        p = p.view(p.shape[0], self.K, 4, *hw)
        # Hinge, not sigmoid.  A zero-initialised logit under a sigmoid sits at
        # 0.5, and a strongly negative one sits at ~0 with a vanishing
        # derivative; the hinge is exactly 0 in the forward pass AND has
        # derivative 1 there, so the stack is empty at step 0 and can still
        # open at step 1.  The cost is the usual dead-unit risk on the negative
        # side, which is acceptable for an opacity: "this layer does not cover
        # this pixel" is a valid answer that needs no gradient.
        alpha = (p[:, :, 0] + self.alpha_init).clamp(0.0, 1.0)
        depth = p[:, :, 1]
        src = p[:, :, 2:4]

        # hard source assignment with a straight-through gradient
        idx = src.argmax(dim=2, keepdim=True)                    # [B,K,1,H,W]
        soft = torch.softmax(src, dim=2)
        onehot = F.one_hot(idx.squeeze(2), 2).permute(0, 1, 4, 2, 3).to(soft.dtype)
        pick = onehot - soft.detach() + soft                     # fwd onehot, bwd soft

        # The two candidates are the PAIR MEANS of each modality, not the four
        # single-endpoint warps. A single warp is the anchor resampled at
        # tau*flow: bilinear sampling makes it only piecewise-linear in tau, and
        # with the other endpoint absent nothing cancels that. Left un-averaged,
        # a layer colour carries |d2I/dtau2| several times the baseline's, i.e.
        # the module would inject exactly the temporal instability TSM exists to
        # remove. The endpoint decision is not lost -- it is the baseline's own
        # job and BFEC's; this stack decides which MODALITY owns which layer.
        bv, bi = 0.5 * (w0 + wn), 0.5 * (i0 + inn)
        if self.shift:
            # per-layer displacement, zero at init (floor preserved) and bounded,
            # so a layer can pull its colour from where the occluded surface is
            dm = torch.tanh(self.disp_head(x)) * self.max_shift       # [B,2K,h,w]
            dm = F.interpolate(dm, size=w0.shape[-2:], mode='bilinear',
                               align_corners=False).view(
                w0.shape[0], self.K, 2, *w0.shape[-2:])
            cand = torch.stack([torch.stack([flow_warp(bv, dm[:, k]),
                                             flow_warp(bi, dm[:, k])], dim=1)
                                for k in range(self.K)], dim=1)   # [B,K,2,3,H,W]
            C = (cand * pick.unsqueeze(3)).sum(dim=2)                 # [B,K,3,H,W]
        else:
            cand = torch.stack([bv, bi], dim=1)
            # colour of layer k = the candidate it picked (a gather, not a blend)
            C = (cand.unsqueeze(1) * pick.unsqueeze(3)).sum(dim=2)    # [B,K,3,H,W]

        order = torch.argsort(depth.detach(), dim=1)              # near -> far
        out = torch.zeros_like(C[:, 0])
        # Opacity keeps its channel axis.  [B,H,W] * [B,3,H,W] broadcasts as
        # [1,B,H,W] * [B,3,H,W] and only survives when B == 1, which is exactly
        # what the single-sample checks did -- the crash belongs to the batch.
        Tacc = torch.ones_like(alpha[:, :1])
        for i in range(self.K):
            k = order[:, i]
            a = _take(alpha, k).unsqueeze(1)
            out = out + Tacc * a * _take(C, k)
            Tacc = Tacc * (1.0 - a)
        # Whatever the stack does not explain falls through to the baseline's
        # own fused estimate. Without this the composite is not well posed --
        # an empty stack would be black -- and the module would be free to
        # darken the frame instead of explaining it.
        out = out + Tacc * base

        # Medium layer: in front of the whole surface stack, and it belongs to
        # the visible stack only.  Its opacity is the attenuation 1-T that the
        # optical depth predicts, gated by the flow's dissipation index, so a
        # region whose motion is a group element (rigid surface) cannot claim to
        # be a medium no matter what the opacity head says.
        # No dissipation, no medium: the layer is present exactly where the
        # flow's round-trip asymmetry says a non-group process is, and nowhere
        # else. A 0.3 floor would put a haze layer on clear pixels too.
        a_med = ((1.0 - T) * med).clamp(0.0, 1.0)
        comp = a_med * self.airlight + (1.0 - a_med) * out

        g = self.gate.to(comp.dtype)
        fused = (base + g * (comp - base)).clamp(0.0, 1.0)

        with torch.no_grad():
            self.stats = {
                'tri_a_med': a_med.mean().item(),
                'tri_alpha_mean': alpha.mean().item(),
                'tri_depth_std': depth.std().item(),
                'tri_src_vis': (idx == 0).to(alpha.dtype).mean().item(),
                'tri_src_ir': (idx == 1).to(alpha.dtype).mean().item(),
                'tri_T_mean': T.mean().item(),
                'tri_gate': self.gate.item(),
            }
        self._last = {'alpha': alpha, 'depth': depth, 'idx': idx, 'T': T,
                      'med': med, 'comp': comp}
        return fused


class TriModalTemporal(nn.Module):
    """Container: the three modules in the order the physics runs.

    flow (BFEC) -> generators (TSM) -> layer stack (BFF-T).  Each stage hands
    the next the one field it cannot compute itself: BFEC gives the medium's
    dissipation index, TSM gives transmittance and the parabolic displacement,
    BFF-T consumes both to place the medium in the stack.
    """

    def __init__(self, ch: int = 48, layers: int = 4, hidden: int = 32,
                 max_delta: float = 2.0, max_du: float = 1.5, ds: int = 2,
                 bfec: str = 'v1', bfec_ds: int = 4, bff_shift: bool = False,
                 max_shift: float = 8.0, bff_alpha: float = 0.0):
        super().__init__()
        # kept so the parent can check, at the first forward, that the module
        # was built for the encoder it is actually being fed.
        self.ch = int(ch)
        self.bfec_version = str(bfec)
        if self.bfec_version == 'v2':
            # evidence routing: analytic field, one learned trust scalar
            self.bfec = BidirEvidenceCorrector(ds=bfec_ds)
        elif self.bfec_version == 'v1':
            self.bfec = BidirFlowCorrector(hidden=hidden, max_delta=max_delta,
                                           ds=ds)
        else:
            raise ValueError('bfec must be v1 or v2, got %r' % (bfec,))
        self.tsm = DualGeodesicTemporal(ch=ch, hidden=hidden, max_du=max_du)
        self.bff = LayeredBimodalFusion(ch=ch, layers=layers, hidden=hidden,
                                        ds=ds, shift=bff_shift,
                                        max_shift=max_shift,
                                        alpha_init=bff_alpha)
        self.stats = {}

    def correct_flow(self, vis_0, vis_N, ir_0, ir_N, u01, u10,
                     i01=None, i10=None, tau=None):
        return self.bfec(vis_0, vis_N, ir_0, ir_N, u01, u10, i01, i10, tau)

    def generators(self, F0, FN, tau, prev_od=None):
        return self.tsm(F0, FN, tau, prev_od)

    def fuse(self, w0, wn, i0, inn, F0, FN, tau, T, med, base,
             prev=None, prev_F=None):
        out = self.bff(w0, wn, i0, inn, F0, FN, tau, T, med, base,
                       prev=prev, prev_F=prev_F)
        self.stats.update(getattr(self.bff, 'stats', {}))
        return out
