"""UniVF (VF-Bench, IVF task) driven from M3SVD, one window at a time.

UniVF is a *video* fusion network: it consumes a window of per-modality frames
and emits the fused frames at the centre times of the window.  With a 5-frame
window it returns 3 outputs, and the middle one is the fused version of the
centre input frame.  That is the only alignment that makes sense for it, and it
is also the honest description of the group it belongs to: to produce frame t it
must be handed frame t, which our model never sees.

    python experiments/baselines/univf_m3svd.py --scene 1230_1154 --t 357
"""
import argparse
import os
import sys

import numpy as np
import torch
from PIL import Image

VF = '/home/athena/code/baselines/VF-Bench'
DATA = 'data/M3SVD/test'


def _load_net(dev, ckpt):
    """Import VF-Bench's model without leaving the process chdir'ed into it."""
    cwd = os.getcwd()
    sys.path.insert(0, VF)
    os.chdir(VF)
    try:
        from omegaconf import OmegaConf
        from src.model.net import VideoFusion
        cfg = OmegaConf.load('config/train/ivf-train.yaml')
        net = VideoFusion(model_config=cfg).to(dev).eval()
        sd = torch.load(os.path.join(VF, ckpt), map_location=dev)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit('UniVF checkpoint mismatch: missing=%d unexpected=%d'
                             % (len(missing), len(unexpected)))
    finally:
        os.chdir(cwd)
    return net


class UniVF:
    """Five consecutive frames in, the fused centre frame out."""

    name = 'UniVF'
    year = 'CVPR25'
    sees_middle = True          # it is handed frame t; ours is not

    def __init__(self, dev='cuda', ckpt='output/UniVF-IVF/checkpoint/latest/model.pth',
                 half=2):
        self.dev = dev
        self.half = half
        self.net = _load_net(dev, ckpt)

    @staticmethod
    def _frame(scene, mod, f):
        sub = 'visible_Enhance' if mod == 'vis' else 'infrared_Enhance'
        p = os.path.join(DATA, sub, scene, '%06d.png' % f)
        a = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0
        return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)   # [1,3,H,W]

    @torch.no_grad()
    def window(self, scene, t):
        """Return the fused centre frame as an RGB tensor [3,H,W] in [0, 1]."""
        frames = list(range(t - self.half, t + self.half + 1))
        vis = torch.stack([self._frame(scene, 'vis', f) for f in frames], dim=1)
        ir = torch.stack([self._frame(scene, 'ir', f) for f in frames], dim=1)
        out, _ = self.net(ir.to(self.dev), vis.to(self.dev))   # (ir, rgb) order
        return out[0, self.half].clamp(0, 1).float().cpu()

    def __call__(self, scene, t):
        return self.window(scene, t)


def luma(rgb):
    """Same BT.601 weights the rest of the repo uses on tensors/arrays."""
    if isinstance(rgb, torch.Tensor):
        a = rgb.detach().float().cpu().numpy()
    else:
        a = np.asarray(rgb, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 3:
        a = a.transpose(1, 2, 0)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--t', type=int, required=True)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    net = UniVF()
    rgb = net.window(args.scene, args.t)
    y = luma(rgb)
    print('%s t=%d  luma mean %.3f  range %.3f..%.3f'
          % (args.scene, args.t, y.mean(), y.min(), y.max()))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        a = (rgb.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        Image.fromarray(a).save(args.out)
        print('wrote', args.out)


if __name__ == '__main__':
    main()
