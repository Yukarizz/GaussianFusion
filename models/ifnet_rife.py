"""RIFE's IFNet, reimplemented here so this project trains its own interpolator.

Why this exists
---------------
Every previous variant estimated flow on the two anchors and then assumed
constant velocity, taking displacement = tau * flow. That assumption is wrong
exactly where the ghost lives, and a frozen Spynet cannot repair it. RIFE does
not do this: it regresses the flow *at the target time* directly, coarse to
fine, and emits the occlusion mask along with it.

Measured on the 12 clean large-motion windows, scored against T
(ghost = projection of the error onto the double-exposure direction):

    blend            24.87 dB / 0.1312 LPIPS / ghost 1.000
    our model        23.26 dB / 0.2388 LPIPS / ghost 0.647
    RIFE both modes  27.10 dB / 0.0981 LPIPS / ghost 0.430

So there is ~3.8 dB and two thirds of the residual ghosting sitting in the
interpolation itself, not in the fusion rule. This module is that interpolator,
trained on this dataset -- only the architecture and the initialisation are
RIFE's, no RIFE output is ever used as a result.

Interface
---------
    flow, mask = IFNet(vis_0, vis_N)
    flow[:, 0:2]  displacement that samples the frame at t from frame 0
    flow[:, 2:4]  displacement that samples the frame at t from frame N
i.e. exactly RIFE's convention `warp(img0, flow[:, :2])`.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from warp_utils import flow_warp


def conv(inp, outp, k=3, s=1, p=1, d=1):
    return nn.Sequential(
        nn.Conv2d(inp, outp, k, s, p, dilation=d, bias=True),
        nn.PReLU(outp),
    )


class IFBlock(nn.Module):
    """One coarse-to-fine stage: predict a flow increment at 1/scale resolution."""

    def __init__(self, in_planes, c=64):
        super().__init__()
        self.conv0 = nn.Sequential(
            conv(in_planes, c // 2, 3, 2, 1),
            conv(c // 2, c, 3, 2, 1),
        )
        self.convblock = nn.Sequential(*[conv(c, c) for _ in range(8)])
        self.lastconv = nn.ConvTranspose2d(c, 5, 4, 2, 1)

    def forward(self, x, flow, scale):
        H, W = x.shape[-2], x.shape[-1]
        if scale != 1:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode='bilinear',
                              align_corners=False)
        if flow is not None:
            flow_in = F.interpolate(flow, size=x.shape[-2:], mode='bilinear',
                                    align_corners=False)
            # rescale the displacement from its own grid to this one
            flow_in = flow_in * (x.shape[-1] / flow.shape[-1])
            x = torch.cat((x, flow_in), 1)
        x = self.conv0(x)
        x = self.convblock(x) + x
        tmp = self.lastconv(x)
        th, tw = tmp.shape[-2], tmp.shape[-1]
        # one unit on this grid is (W / tw) pixels on the input grid
        ratio = float(W) / float(tw)
        tmp = F.interpolate(tmp, size=(H, W), mode='bilinear', align_corners=False)
        return tmp[:, :4] * ratio, tmp[:, 4:5]


class IFNet(nn.Module):
    def __init__(self, scales=(4, 2, 1)):
        super().__init__()
        self.scales = scales
        self.block0 = IFBlock(6, c=240)
        self.block1 = IFBlock(13 + 4, c=150)
        self.block2 = IFBlock(13 + 4, c=90)

    def forward(self, img0, img1):
        flow, mask, warped0, warped1 = None, None, img0, img1
        masks = []
        for i, blk in enumerate((self.block0, self.block1, self.block2)):
            if flow is not None:
                flow_d, mask_d = blk(
                    torch.cat((img0, img1, warped0, warped1, mask), 1),
                    flow, scale=self.scales[i])
                flow = flow + flow_d
                mask = mask + mask_d
            else:
                flow, mask = blk(torch.cat((img0, img1), 1), None,
                                 scale=self.scales[i])
            masks.append(torch.sigmoid(mask))
            warped0 = flow_warp(img0, flow[:, 0:2])
            warped1 = flow_warp(img1, flow[:, 2:4])
        return flow, masks[-1]


def load_rife_weights(model, onnx_path, verbose=True):
    """Copy RIFE's published IFNet weights into this module.

    Initialisation only. RIFE trains its interpolator for hundreds of thousands
    of steps on Vimeo triplets; three epochs here is ~1.8k steps, which from
    scratch produces a blurred flow field. The weights are a starting point that
    our own training then adapts to this 8-frame-gap, dual-modality setting.
    """
    import onnx
    from onnx import numpy_helper

    g = onnx.load(onnx_path).graph
    tensors = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    sd = {}
    for b in ('block0', 'block1', 'block2'):
        for j in range(2):
            for k in ('weight', 'bias'):
                n = f'{b}.conv0.{j}.0.{k}'
                if n in tensors:
                    sd[f'{b}.conv0.{j}.0.{k}'] = torch.from_numpy(tensors[n])
        for j in range(8):
            for k in ('weight', 'bias'):
                n = f'{b}.convblock.{j}.conv.{k}'
                if n in tensors:
                    sd[f'{b}.convblock.{j}.0.{k}'] = torch.from_numpy(tensors[n])
            n = f'{b}.convblock.{j}.beta'
            if n in tensors:
                beta = torch.from_numpy(tensors[n]).reshape(-1)
                sd[f'{b}.convblock.{j}.1.weight'] = beta
        for k in ('weight', 'bias'):
            n = f'{b}.lastconv.{k}'
            if n in tensors:
                sd[f'{b}.lastconv.{k}'] = torch.from_numpy(tensors[n])

    own = model.state_dict()
    good, bad = {}, []
    for k, v in sd.items():
        if k in own and own[k].shape == v.shape:
            good[k] = v
        else:
            bad.append((k, tuple(v.shape),
                        tuple(own[k].shape) if k in own else None))
    model.load_state_dict(good, strict=False)
    if verbose:
        print(f'IFNet: loaded {len(good)}/{len(own)} tensors from RIFE '
              f'({onnx_path})')
        for k, a, b in bad[:5]:
            print(f'  skipped {k}: onnx {a} vs here {b}')
    return len(good)
