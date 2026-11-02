"""Can the Gaussian render be trained into an image?

Freeze everything except the render colour head (conv_color) and the residual
head, anchor the output on the render (res_anchor_gauss), and overfit four
windows for a few hundred steps. If the render can reach a normal PSNR and a
normal sharpness ratio in that budget, the architecture is fine and the only
problem was that this branch was never supervised. If it cannot, the section 5
sigmoid on the colour and the 1/2-resolution point grid are the suspects.
"""
import json
import os
import sys
from pathlib import Path

os.environ['OVERFIT_REGRESS_OUT'] = '0'
sys.path.insert(0, '.')
import kornia
import kornia.losses
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torchvision import transforms

import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
G = 8
WINS = [('1230_1154', 368), ('1230_1154', 336), ('0117_1620', 80), ('0118_1803', 256)]


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def psnr(o, t):
    return float(-10 * torch.log10(((o - t) ** 2).mean() + 1e-12))


def sharp(x):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]],
                     dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    return float(F.conv2d(kornia.color.rgb_to_grayscale(x), k, padding=1).var()) * 1000.0


def main():
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    A, IA, B, IB, T = [], [], [], [], []
    for clip, L in WINS:
        vf = sorted((VID / clip).glob('*.png'))
        A.append(ld(vf[L]))
        B.append(ld(vf[L + G]))
        IA.append(ld(IRDIR / clip / vf[L].name))
        IB.append(ld(IRDIR / clip / vf[L + G].name))
        T.append(ftgt(ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)))
    A, IA, B, IB, T = (torch.cat(x) for x in (A, IA, B, IB, T))
    tau = torch.full((len(WINS),), 0.5, device=dev)

    cfg = yaml.safe_load(open('configs/train/train-m3svd-rife.yaml'))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load('save/run_reg_v1/best.pth', map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=False)
    m.eval()
    m.res_anchor_gauss = True

    for p in m.parameters():
        p.requires_grad = False
    train = list(m.conv_color.parameters()) + list(m.res_head.parameters())
    for p in train:
        p.requires_grad = True
    print('trainable tensors %d  params %.3fM' % (len(train), sum(p.numel() for p in train) / 1e6))

    def report(tag):
        with torch.no_grad():
            y = m(A, IA, B, IB, scale=(1.0, 1.0), tau=tau)
            y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
            ps = [psnr(y[i:i + 1], T[i:i + 1]) for i in range(len(WINS))]
            gt_sh = [sharp(T[i:i + 1]) for i in range(len(WINS))]
            sh = [sharp(y[i:i + 1]) for i in range(len(WINS))]
        print('%-8s PSNR %s mean %6.2f | sharp ratio %.2f'
              % (tag, ' '.join('%5.2f' % p for p in ps), sum(ps) / len(ps),
                 (sum(sh) / len(sh)) / (sum(gt_sh) / len(gt_sh))))
        return sum(ps) / len(ps)

    report('step0')

    opt = torch.optim.Adam(train, lr=2e-3)
    ssim = kornia.losses.SSIMLoss(5, reduction='mean')
    m.train()
    for it in range(1, 401):
        y = m(A, IA, B, IB, scale=(1.0, 1.0), tau=tau)
        y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1)
        loss = F.l1_loss(y, T) + 0.5 * ssim(y, T)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if it % 100 == 0:
            m.eval()
            print('it %3d  loss %.4f' % (it, float(loss)), end='  ')
            report('')
            m.train()

    m.eval()
    report('final')
    with torch.no_grad():
        y = m(A, IA, B, IB, scale=(1.0, 1.0), tau=tau)
        y = (y[0] if isinstance(y, tuple) else y).clamp(0, 1).clone()
    for i, (clip, L) in enumerate(WINS):
        Image.fromarray((y[i].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save(
            'save/of_%d.png' % i)
        Image.fromarray((T[i].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')).save(
            'save/ofgt_%d.png' % i)
    print('wrote save/of_*.png')


if __name__ == '__main__':
    main()
