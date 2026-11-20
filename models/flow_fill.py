"""Fill the flow where it cannot be trusted, from the flow around it.

The forward-backward cycle says where a displacement has a real correspondence at
both ends.  Near the frame border, content that has left the image has none: the
frozen network still emits a vector there, but it is an extrapolation, and on the
bus in 1230_1154 it is 12-36 px where the structure actually moved 92 px.  The
symptom is a roof unit that fuses into a half-transparent smear.

The repair is deliberately dumb: keep the vectors where the cycle closes, diffuse
the nearest trusted vectors into the rest.  No learning, so nothing here can
change step 0.

Reach matters.  A 3x3 diffusion climbs one pixel per pass and the untrusted band
along a fast object's border is tens of pixels wide, so the diffusion runs on a
1/4-resolution copy and is sampled back up: 16 passes there reach 64 px at full
resolution.
"""
import torch
import torch.nn.functional as F


def _dilate_fill(f, w, iters):
    """Diffuse known values (w = 1, [B,1,H,W]) into unknown ones, 3x3, 1 px/pass."""
    c = f.shape[1]
    kc = torch.ones(c, 1, 3, 3, device=f.device, dtype=f.dtype)
    k1 = torch.ones(1, 1, 3, 3, device=f.device, dtype=f.dtype)
    for _ in range(int(iters)):
        num = F.conv2d(f * w, kc, padding=1, groups=c)
        den = F.conv2d(w, k1, padding=1)
        gain = (den > 1e-4) & (w < 0.5)
        f = torch.where(gain, num / den.clamp(min=1e-4), f)
        w = torch.where(gain, torch.ones_like(w), w)
    return f, w


def fill_flow(f, conf, thr=0.5, iters=16, scale=4):
    """Replace low-confidence vectors by a diffusion of trusted neighbours.

    Args:
        f:     [B, 2, H, W] full displacement, in pixels.
        conf:  [B, 1, H, W] in (0, 1]; 1 means the cycle closes.
        thr:   below this the vector is treated as extrapolation.
        iters: diffusion passes at 1/scale resolution.
        scale: downsample factor that gives the diffusion its reach.

    Returns:
        (filled flow with the same shape, fraction of pixels replaced)
    """
    w = (conf > float(thr)).to(f.dtype)
    replaced = float((1.0 - w).mean())
    if replaced == 0.0:
        return f, 0.0

    h, wd = f.shape[-2:]
    sh, sw = max(h // scale, 1), max(wd // scale, 1)

    wl = F.interpolate(w, size=(sh, sw), mode='area')
    fl = F.interpolate(f * w, size=(sh, sw), mode='area') / wl.clamp(min=1e-4)
    known = (wl > 0.5).to(f.dtype)
    fl = fl * known
    fl, _ = _dilate_fill(fl, known, iters)
    up = F.interpolate(fl, size=(h, wd), mode='bilinear', align_corners=False)

    out = torch.where(w > 0.5, f, up)
    return out, replaced
