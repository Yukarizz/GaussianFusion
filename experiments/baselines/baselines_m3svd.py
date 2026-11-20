"""The published methods, run exactly as their own test scripts run them.

Every method here is a single-image operator: (vis_t, ir_t) -> fused_t.  That
is not a simplification on our side, it is the whole point -- it means they can
only enter our protocol at a same-instant row, and that taking part in the
sub-frame comparison requires feeding them interpolated frames.  Handing them
the real middle frames instead would give them information our model never
receives.

Nothing about the official inference is altered: same weights, same grayscale
single-channel input, same output post-processing.  The post-processing is worth
naming because it is not neutral:

  CDDFuse, EMMA   min-max stretch the output to [0, 1] (their test scripts do)
  DCEvo           do NOT stretch; the decoder output is used as-is and only the
                  uint8 conversion clips it

The stretch is a calibration, not a modelling choice: it forces the output to
span the same range as a GT that already spans it, which can only raise PSNR.
`stretch=False` is provided so the size of that effect can be measured rather
than guessed.

Colour is deliberately not synthesised: no metric we report needs it (all of
them are luma-only), and inventing a chroma path would add one more difference
between us and them.
"""
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn as nn

CDD_DIR = '/home/athena/code/baselines/mmif-cddfuse'
EMMA_DIR = '/home/athena/code/baselines/MMIF-EMMA'
DCEVO_DIR = '/home/athena/code/baselines/DCEvo'


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _stretch(t):
    """min-max to [0, 1] -- what the CDDFuse/EMMA test scripts do."""
    lo = t.min()
    hi = t.max()
    return (t - lo) / (hi - lo).clamp_min(1e-8)


def _pad32(a):
    h, w = a.shape
    ph, pw = (-h) % 32, (-w) % 32
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw)), mode='reflect')
    return a, h, w


class CDDFuse:
    name = 'CDDFuse'
    year = 'CVPR23'

    def __init__(self, dev='cuda', stretch=True):
        net = _load(os.path.join(CDD_DIR, 'net.py'), 'cddfuse_net')
        self.dev = dev
        self.stretch = stretch
        self.E = nn.DataParallel(net.Restormer_Encoder()).to(dev).eval()
        self.D = nn.DataParallel(net.Restormer_Decoder()).to(dev).eval()
        self.B = nn.DataParallel(net.BaseFeatureExtraction(dim=64, num_heads=8)).to(dev).eval()
        self.F = nn.DataParallel(net.DetailFeatureExtraction(num_layers=1)).to(dev).eval()
        ck = torch.load(os.path.join(CDD_DIR, 'models', 'CDDFuse_IVF.pth'), map_location=dev)
        # the released file still carries the DIDFuse key names
        self.E.load_state_dict(ck['DIDF_Encoder'])
        self.D.load_state_dict(ck['DIDF_Decoder'])
        self.B.load_state_dict(ck['BaseFuseLayer'])
        self.F.load_state_dict(ck['DetailFuseLayer'])

    @torch.no_grad()
    def __call__(self, vis, ir):
        v = torch.from_numpy(np.ascontiguousarray(vis))[None, None].float().to(self.dev)
        i = torch.from_numpy(np.ascontiguousarray(ir))[None, None].float().to(self.dev)
        vb, vd, _ = self.E(v)
        ib, id_, _ = self.E(i)
        fb = self.B(vb + ib)
        fd = self.F(vd + id_)
        out, _ = self.D(v, fb, fd)
        o = torch.from_numpy(out[0, 0].float().cpu().numpy())
        return _stretch(o).numpy() if self.stretch else o.numpy()


class EMMA:
    name = 'EMMA'
    year = 'CVPR24'

    def __init__(self, dev='cuda', stretch=True):
        m = _load(os.path.join(EMMA_DIR, 'nets', 'Ufuser.py'), 'emma_ufuser')
        self.dev = dev
        self.stretch = stretch
        self.net = m.Ufuser().to(dev).eval()
        self.net.load_state_dict(
            torch.load(os.path.join(EMMA_DIR, 'model', 'EMMA.pth'), map_location=dev))

    @torch.no_grad()
    def __call__(self, vis, ir):
        vp, h, w = _pad32(vis)
        ip, _, _ = _pad32(ir)
        v = torch.from_numpy(np.ascontiguousarray(vp))[None, None].float().to(self.dev)
        i = torch.from_numpy(np.ascontiguousarray(ip))[None, None].float().to(self.dev)
        # official call order is (ir, vi) -- test.py: data_Fuse = model(ir, vi)
        out = self.net(i, v)
        o = torch.from_numpy(out[0, 0][:h, :w].float().cpu().numpy())
        return _stretch(o).numpy() if self.stretch else o.numpy()


class DCEvo:
    """Pure-fusion branch only.  The task-guided branch needs detection labels,
    which M3SVD does not have, and the official test resizes to 768x1024 before
    inference -- that resize changes sharpness, so it is removed here and the
    native 640x480 is used.  Their decoder is fed 0.5*vis + 0.5*ir."""
    name = 'DCEvo'
    year = 'CVPR25'

    def __init__(self, dev='cuda', stretch=False):
        sys.path.insert(0, DCEVO_DIR)
        net = _load(os.path.join(DCEVO_DIR, 'sleepnet.py'), 'dcevo_sleepnet')
        self.dev = dev
        self.stretch = stretch
        self.E = nn.DataParallel(net.DE_Encoder()).to(dev).eval()
        self.D = nn.DataParallel(net.DE_Decoder()).to(dev).eval()
        self.LF = nn.DataParallel(net.LowFreqExtractor(dim=64)).to(dev).eval()
        self.HF = nn.DataParallel(net.HighFreqExtractor(num_layers=3)).to(dev).eval()
        ck = torch.load(os.path.join(DCEVO_DIR, 'ckpt', 'DCEvo_fusion.pth'),
                        map_location=dev)
        self.E.load_state_dict(ck['DE_Encoder'])
        self.D.load_state_dict(ck['DE_Decoder'])
        self.LF.load_state_dict(ck['LowFreqExtractor'])
        self.HF.load_state_dict(ck['HighFreqExtractor'])

    @torch.no_grad()
    def __call__(self, vis, ir):
        v = torch.from_numpy(np.ascontiguousarray(vis))[None, None].float().to(self.dev)
        i = torch.from_numpy(np.ascontiguousarray(ir))[None, None].float().to(self.dev)
        vb, vd, _ = self.E(v)
        ib, id_, _ = self.E(i)
        fb = self.LF(ib + vb)
        fd = self.HF(id_ + vd)
        out, _ = self.D(0.5 * v + 0.5 * i, fb, fd)
        o = torch.from_numpy(np.clip(out[0, 0].float().cpu().numpy(), 0.0, 1.0))
        return _stretch(o).numpy() if self.stretch else o.numpy()


BUILDERS = {'cddfuse': CDDFuse, 'emma': EMMA, 'dcevo': DCEvo}


def build(name, dev='cuda', stretch=None):
    cls = BUILDERS[name.lower()]
    if stretch is None:
        return cls(dev)
    return cls(dev, stretch=stretch)
