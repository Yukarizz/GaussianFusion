"""RIFE-4.9 as a frozen, pretrained flow provider.

The exported ONNX graph is replayed in PyTorch by rife_graph.RifeGraph, so the
pretrained weights are ordinary tensors living on the same device as the rest of
the model, and the flow comes out of the middle of the network (the two grids
that the final GridSample nodes use) rather than out of the rendered image.

Contract with GaussianFusion: it wants flow_01 such that
`flow_warp(vis_0, -tau * flow_01)` lands on frame tau. RIFE gives the sampling
offset d0 (in pixels) for img0, so flow_01 = -d0 / tau.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # package-relative when imported as models.rife_flow
    from .rife_graph import RifeGraph
except ImportError:  # pragma: no cover
    from rife_graph import RifeGraph

EXPOSE = {
    'flow0': '/Concat_39_output_0',   # grid offset used to sample img0
    'flow1': '/Concat_40_output_0',   # grid offset used to sample img1
    'mask': '/Sigmoid_output_0',      # RIFE's own blend weight
    'img': 'output',                  # RIFE's merged middle frame
}


class RifeFlow(nn.Module):
    def __init__(self, onnx_path, scale=1.0):
        super().__init__()
        self.net = RifeGraph(onnx_path, expose=EXPOSE)
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.net.eval()
        self.scale = float(scale)

    def train(self, mode=True):  # never train the teacher
        super().train(False)
        return self

    def forward(self, vis_0, vis_1, tau, return_mask=False, return_image=False):
        """Returns (flow_01, flow_10[, mask][, image]) in GaussianFusion's convention.

        mask is RIFE's own blend weight for this pair, at input resolution:
        merged = mask * warp(vis_0) + (1 - mask) * warp(vis_1).
        image is that merged frame, i.e. RIFE's own answer for t = tau.
        """
        H, W = vis_0.shape[2], vis_0.shape[3]
        x0, x1 = vis_0, vis_1
        if self.scale != 1.0:
            x0 = F.interpolate(vis_0.float(), scale_factor=self.scale, mode='bilinear', align_corners=False)
            x1 = F.interpolate(vis_1.float(), scale_factor=self.scale, mode='bilinear', align_corners=False)
        h, w = x0.shape[2], x0.shape[3]
        t = tau.reshape(-1).float()
        if t.numel() == 1:
            t = t.repeat(x0.shape[0])
        # fp32 on purpose: this net was trained in fp32 and half precision
        # inside its 8-stage pyramid costs ~0.3px of flow accuracy.
        # the graph wants one scalar timestep; all samples in a batch share tau
        with torch.no_grad(), torch.autocast('cuda', enabled=False):
            out = self.net(x0.float(), x1.float(), t[:1])
            f0 = out['flow0'][:, :, :h, :w].float()
            f1 = out['flow1'][:, :, :h, :w].float()
            mk = out['mask'].float() if return_mask else None
            im = out['img'].float() if return_image else None
        d0 = torch.stack([f0[:, 0] * (w - 1) / 2.0, f0[:, 1] * (h - 1) / 2.0], dim=1)
        d1 = torch.stack([f1[:, 0] * (w - 1) / 2.0, f1[:, 1] * (h - 1) / 2.0], dim=1)
        if self.scale != 1.0:
            d0 = F.interpolate(d0, size=(H, W), mode='bilinear', align_corners=True) / self.scale
            d1 = F.interpolate(d1, size=(H, W), mode='bilinear', align_corners=True) / self.scale
        tt = tau.reshape(-1, 1, 1, 1).to(d0.dtype)
        if tt.numel() == 1:
            tt = tt.expand(d0.shape[0], 1, 1, 1)
        flow_01 = -d0 / tt.clamp(min=1e-3)
        flow_10 = -d1 / (1.0 - tt).clamp(min=1e-3)
        out_tuple = [flow_01.to(vis_0.dtype), flow_10.to(vis_0.dtype)]
        if return_mask:
            if mk.dim() == 4 and mk.shape[1] != 1:
                mk = mk[:, :1]
            if mk.shape[-2:] != (H, W):
                mk = F.interpolate(mk, size=(H, W), mode='bilinear', align_corners=False)
            out_tuple.append(mk.clamp(0.0, 1.0).to(vis_0.dtype))
        if return_image:
            if im.shape[-2:] != (H, W):
                im = F.interpolate(im, size=(H, W), mode='bilinear', align_corners=False)
            out_tuple.append(im.clamp(0.0, 1.0).to(vis_0.dtype))
        return tuple(out_tuple)
