"""CPU-only ghost scoring of RIFE (all three GPUs are busy training).

Answers exactly the question that was asked: is RIFE's interpolation actually
free of the translucent double image, measured by the same projection that says
the model only removes one third of it?

No model, no Spynet -> no GPU tensors. Both RIFE variants and the target are
built from images alone.
"""
import sys, json
from pathlib import Path

import numpy as np
import torch
import kornia
import lpips as lpips_lib
import onnxruntime as ort
from PIL import Image
from torchvision import transforms

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
ONNX = '/home/zeyang/vfi/rife49.onnx'
to_t = transforms.ToTensor()
LP = lpips_lib.LPIPS(net='alex').eval()
sess = ort.InferenceSession(ONNX, providers=['CPUExecutionProvider'])


def rife(a, b, t=0.5):
    o = sess.run(None, {'img0': a.numpy().astype(np.float32),
                        'img1': b.numpy().astype(np.float32),
                        'timestep': np.array([t], dtype=np.float32)})[0]
    return torch.from_numpy(o).clamp(0, 1)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def ghost_coef(out, T, blend, frac=0.10):
    with torch.no_grad():
        g = luma(blend) - luma(T)
        e = luma(out) - luma(T)
        thr = torch.quantile(g.abs().flatten(), 1.0 - frac)
        m = (g.abs() >= thr).to(g.dtype)
        return float((e * g * m).sum() / ((g * g * m).sum() + 1e-8))


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


def main():
    ref = json.loads(Path('save/clean_motion.json').read_text())
    wins = [(r['clip'], r['L']) for r in ref['per']]
    keys = ('blend', 'dual_rife', 'rife_irgt')
    acc = {k: [] for k in keys}
    for name, L in wins:
        vf = sorted((VID / name).glob('*.png'))
        ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0)
        a, b = ld(vf[L]), ld(vf[L + 8])
        ia, ib = ld(IRDIR / name / vf[L].name), ld(IRDIR / name / vf[L + 8].name)
        g_, ig = ld(vf[L + 4]), ld(IRDIR / name / vf[L + 4].name)
        T = ftgt(g_, ig)
        outs = {
            'blend': ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib),
            'dual_rife': ftgt(rife(a, b), rife(ia, ib)),
            'rife_irgt': ftgt(rife(a, b), ig),
        }
        row = []
        for k in keys:
            o = outs[k]
            r = (psnr(o, T), float(LP(o * 2 - 1, T * 2 - 1).item()), ghost_coef(o, T, outs['blend']))
            acc[k].append(r)
            row.append('%s %5.2f/%5.3f/%+5.2f' % (k[:9], r[0], r[1], r[2]))
        print('%-11s L%-4d ' % (name, L) + '  '.join(row), flush=True)

    print()
    print('%-12s %8s %8s %10s' % ('method', '->T dB', 'LPIPS', 'ghost'))
    print('-' * 42)
    for k in keys:
        p = sum(x[0] for x in acc[k]) / len(acc[k])
        l = sum(x[1] for x in acc[k]) / len(acc[k])
        gh = sum(x[2] for x in acc[k]) / len(acc[k])
        print('%-12s %8.2f %8.4f %10.3f' % (k, p, l, gh))


if __name__ == '__main__':
    main()
