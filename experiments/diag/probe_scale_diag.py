"""The bus window gets *worse* at full res. Is the flow itself breaking?

Print mean |tau*flow| (pixels of displacement at t=tau) and the midpoint PSNR for
the visible pair at several working resolutions. If the displacement blows up at
1.0 while staying sane at 0.5, the graph is misbehaving on this input size and
the +0.3 dB from full res is not usable.
"""
import sys
from pathlib import Path

sys.path.insert(0, '.')
import torch
from PIL import Image
from torchvision import transforms

from models.rife_flow import RifeFlow

dev = torch.device('cuda')
to_t = transforms.ToTensor()
G, TAU = 8, 0.5
VID = Path('data/M3SVD/test/visible_Enhance')
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


WINS = [('1230_1154', 368), ('0117_1620', 80), ('0118_1803', 208)]
tau = torch.tensor([TAU], device=dev)

for scale in (0.5, 0.75, 1.0):
    rf = RifeFlow('/home/zeyang/vfi/rife49.onnx', scale=scale).to(dev).eval()
    print('=== scale %.2f' % scale)
    for clip, L in WINS:
        vf = sorted((VID / clip).glob('*.png'))
        a, b, g_ = ld(vf[L]), ld(vf[L + G]), ld(vf[L + G // 2])
        with torch.inference_mode():
            f01, f10, im = rf(a, b, tau, return_image=True)
        d = (f01 * TAU).abs().mean(dim=1)
        print('  %-11s L%-4d  |d0| mean %6.2f px  p95 %6.2f  max %7.2f | mid PSNR %5.2f' % (
            clip, L, d.mean(), torch.quantile(d.flatten(), 0.95), d.max(),
            psnr(im.clamp(0, 1), g_)))
    del rf
    torch.cuda.empty_cache()
