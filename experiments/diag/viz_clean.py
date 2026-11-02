"""Clean-window comparison: GT | T | blend | old | new, with a 3x crop on the
largest anchor difference.  No metric that depends on the corrupted window.
"""
import sys
import os
from pathlib import Path

import numpy as np
import torch
import yaml
import kornia
import lpips as lpips_lib
from PIL import Image, ImageDraw
from torchvision import transforms

sys.path.insert(0, '.')
import models

os.environ['OVERFIT_REGRESS_OUT'] = '1'

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
# the four windows verified free of exposure jumps (1207_1712 is corrupted at 456)
SEGS = [("0115_1834", 225), ("0114_1551", 381), ("0114_1609", 815),
        ("0112_1732", 212)]
G = 8
W, H, BS, S = 640, 480, 160, 3
CW = BS * S


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def hf(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     device=x.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    return float((torch.nn.functional.conv2d(x, k, padding=1, groups=3) ** 2).mean()) * 1e4


def load_model(ckpt, cfg_path, dev):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


def main():
    dev = 'cuda'
    new = load_model('save/run_reg_v1/epoch_2.pth', 'configs/train/train-m3svd-reg.yaml', dev)
    old = load_model('save/run_fres_v1/epoch_3.pth', 'configs/train/train-m3svd-fres.yaml', dev)
    LP = lpips_lib.LPIPS(net='alex').to(dev).eval()
    to_t = transforms.ToTensor()
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    out = Path('save/vis_clean')
    out.mkdir(parents=True, exist_ok=True)

    acc = {k: [] for k in ('new', 'old', 'blend')}
    print('%-11s %8s %8s %8s   %s' % ('clip', 'new', 'old', 'blend', '(dB against T / LPIPS / HF)'))
    print('-' * 78)
    for video, L in SEGS:
        vf = sorted((VID / video).glob('*.png'))
        a, b = ld(vf[L]), ld(vf[L + G])
        ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
        g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
        tau = torch.tensor([0.5], device=dev)
        with torch.inference_mode():
            y_new = new(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            if isinstance(y_new, tuple):
                y_new = y_new[0]
            y_old = old(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
            if isinstance(y_old, tuple):
                y_old = y_old[0]
            y_bld = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
            T = ftgt(g, ig)
        cand = [('new', y_new.clamp(0, 1)), ('old', y_old.clamp(0, 1)), ('blend', y_bld)]
        line = '%-11s' % video
        for k, x in cand:
            ps = float(-10 * torch.log10(((x - T) ** 2).mean() + 1e-12))
            lp = float(LP(x * 2 - 1, T * 2 - 1).item())
            acc[k].append((ps, lp, hf(x)))
            line += '  %5.2f/%.3f/%4.0f' % (ps, lp, hf(x))
        print(line, flush=True)

        # crop where the anchors differ most (the object actually moved)
        d = (a - b).abs().mean(1, keepdim=True)
        d = torch.nn.functional.avg_pool2d(d, 9, 1, 4)
        cy, cx = np.unravel_index(int(d[0, 0].argmax()), d.shape[-2:])
        cy, cx = int(cy * 4) + 4, int(cx * 4) + 4
        y0 = min(max(cy - BS // 2, 0), H - BS)
        x0 = min(max(cx - BS // 2, 0), W - BS)

        def crop3(x):
            im = transforms.ToPILImage()(x[0].clamp(0, 1).cpu()).crop((x0, y0, x0 + BS, y0 + BS))
            return im.resize((CW, CW), Image.BICUBIC)

        canvas = Image.new('RGB', (W * 3, (H + 22) * 2 + CW * 2), 'white')
        dr = ImageDraw.Draw(canvas)
        row1 = [('GT middle', g), ('T = max(Yv,Yi)', T), ('blend (no interp)', y_bld)]
        row2 = [('old fres_v1', y_old), ('new reg+lap', y_new), (None, None)]
        for i, (lab, x) in enumerate(row1 + row2):
            if lab is None:
                continue
            r, c = i // 3, i % 3
            im = transforms.ToPILImage()(x[0].clamp(0, 1).cpu())
            canvas.paste(im, (c * W, r * (H + 22) + 22))
            dr.text((c * W + 6, r * (H + 22) + 5), '%s / %s' % (video, lab), fill='black')
        base = (H + 22) * 2
        zs = [('GT', g), ('blend', y_bld), ('old', y_old), ('new', y_new)]
        canvas = canvas.resize((W * 3, base + CW * 2))
        for i, (lab, x) in enumerate(zs):
            r, c = i // 2, i % 2
            canvas.paste(crop3(x), (c * CW, base + r * CW))
            dr.text((c * CW + 6, base + r * CW + 5), '%s 3x' % lab, fill='black')
        canvas.save(out / ('%s_gap8.png' % video))

    print()
    print('%-10s %8s %8s %7s' % ('method', '->T dB', 'LPIPS', 'HF'))
    print('-' * 36)
    for k in ('new', 'old', 'blend'):
        p = sum(x[0] for x in acc[k]) / len(acc[k])
        l = sum(x[1] for x in acc[k]) / len(acc[k])
        h = sum(x[2] for x in acc[k]) / len(acc[k])
        print('%-10s %8.2f %8.4f %7.1f' % (k, p, l, h))
    print('\nclean-window mean over %d clips' % len(SEGS))


if __name__ == '__main__':
    main()
