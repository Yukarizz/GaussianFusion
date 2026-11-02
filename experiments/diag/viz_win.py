"""Panel view of the one rigid-motion window in the clean set.

Row 1  source material: endpoint A (t=0), midpoint ground truth (t=0.5), endpoint B (t=1)
Row 2  full-frame reconstructions: double exposure, SpyNet flow, RIFE flow (current)
Row 3  the same three, cropped on the bus at 1.4x

Numbers are recomputed here, not pasted from earlier runs, and the regression
output route is forced on because that is the route every checkpoint was trained
through.
"""
import os
os.environ.setdefault('OVERFIT_REGRESS_OUT', '1')

import sys
from math import atan2, cos, sin
from pathlib import Path

import kornia
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms

sys.path.insert(0, '.')
import models

VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
CLIP = os.environ.get('CLIP', '1230_1154')
L = int(os.environ.get('L', 368))
G = 8
BOX = tuple(int(v) for v in os.environ.get('BOX', '260,150,640,435').split(','))
OUT = os.environ.get('OUT', 'save/bus_gt_panels.png')
HEAD = os.environ.get('HEAD', '校车横穿画面')

FP = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
try:
    FP_B = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
    ImageFont.truetype(FP_B, 20, index=2)
except Exception:
    FP_B = FP
_fc = {}


def F(sz, bold=False):
    key = (sz, bold)
    if key not in _fc:
        _fc[key] = ImageFont.truetype(FP_B if bold else FP, sz, index=2)
    return _fc[key]


WHITE = (255, 255, 255)
INK = (28, 28, 28)
MUTED = (122, 122, 122)
GRID = (226, 226, 226)
RED = (165, 45, 45)
TEAL = (15, 110, 86)
AMBER = (140, 85, 10)


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def luma(x):
    return kornia.color.rgb_to_grayscale(x)


def load_model(ckpt, cfg_path):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    return m.eval()


def psnr(o, T):
    return float(-10 * torch.log10(((o - T) ** 2).mean() + 1e-12))


def ghost_coef(out, T, blend, frac=0.10):
    with torch.no_grad():
        e = (luma(out) - luma(T))
        d = (luma(blend) - luma(T))
        thr = torch.quantile(d.abs().flatten(), 1.0 - frac)
        m = d.abs() >= thr
        return float((e[m] * d[m]).sum() / ((d[m] ** 2).sum() + 1e-12))


vf = sorted((VID / CLIP).glob('*.png'))
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
a, b = ld(vf[L]), ld(vf[L + G])
ia, ib = ld(IRDIR / CLIP / vf[L].name), ld(IRDIR / CLIP / vf[L + G].name)
g_, ig = ld(vf[L + G // 2]), ld(IRDIR / CLIP / vf[L + G // 2].name)

reg = load_model('save/run_reg_v1/best.pth', 'configs/train/train-m3svd-reg.yaml')
rif = load_model('save/run_rife_v1/best.pth', 'configs/train/train-m3svd-rife.yaml')
tau = torch.tensor([0.5], device=dev)

with torch.inference_mode():
    T = ftgt(g_, ig)
    blend = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
    y_spy = reg(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_spy = (y_spy[0] if isinstance(y_spy, tuple) else y_spy).clamp(0, 1)
    y_ft = rif(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_ft = (y_ft[0] if isinstance(y_ft, tuple) else y_ft).clamp(0, 1)
    rif.load_state_dict(reg.state_dict(), strict=False)
    rif.ir_mid_warp_blend = 0.0
    y_rife = rif(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_rife = (y_rife[0] if isinstance(y_rife, tuple) else y_rife).clamp(0, 1)
    rif.ir_mid_warp_blend = 1.0
    y_new = rif(a, ia, b, ib, scale=(1.0, 1.0), tau=tau)
    y_new = (y_new[0] if isinstance(y_new, tuple) else y_new).clamp(0, 1)

rows = [
    dict(panels=[
        ('端点 A', 't = 0 · ' + vf[L].name, a, None),
        ('中间帧真值', 't = 0.5 · ' + vf[L + G // 2].name, T, None),
        ('端点 B', 't = 1 · ' + vf[L + G].name, b, None),
    ]),
    dict(panels=[
        ('blend  两帧直接平均', 'PSNR %.2f · ghost %.2f' % (psnr(blend, T), ghost_coef(blend, T, blend)), blend, 'blend'),
        ('RIFE 流 · 红外走解码器（原）', 'PSNR %.2f · ghost %.2f' % (psnr(y_rife, T), ghost_coef(y_rife, T, blend)), y_rife, 'rife'),
        ('RIFE 流 · 红外自流 warp（新）', 'PSNR %.2f · ghost %.2f' % (psnr(y_new, T), ghost_coef(y_new, T, blend)), y_new, 'new'),
    ]),
    dict(panels=[
        ('放大 · 真值', '车身 + 车轮 + 字迹', T, None),
        ('放大 · 红外走解码器（原）', 'PSNR %.2f · ghost %.2f' % (psnr(y_rife, T), ghost_coef(y_rife, T, blend)), y_rife, 'rife'),
        ('放大 · 红外自流 warp（新）', 'PSNR %.2f · ghost %.2f' % (psnr(y_new, T), ghost_coef(y_new, T, blend)), y_new, 'new'),
    ]),
]

print('blend  %.2f / ghost %.3f' % (psnr(blend, T), ghost_coef(blend, T, blend)))
print('spynet %.2f / ghost %.3f' % (psnr(y_spy, T), ghost_coef(y_spy, T, blend)))
print('rife   %.2f / ghost %.3f' % (psnr(y_rife, T), ghost_coef(y_rife, T, blend)))
print('rife-ft %.2f / ghost %.3f' % (psnr(y_ft, T), ghost_coef(y_ft, T, blend)))

CW, CH = 520, 390
PAD, GAP, HDR = 26, 22, 64
W = PAD * 2 + CW * 3 + GAP * 2
TOP = 100
PITCH = HDR + CH + 24
H = TOP + PITCH * 3 + 46
out = Image.new('RGB', (W, H), WHITE)
d = ImageDraw.Draw(out)

d.text((PAD, 30), '%s · %s' % (CLIP, HEAD), font=F(27, True), fill=INK)
d.text((PAD, 68),
       '窗口 8 帧（%s → %s），t = 0.5 取中间帧。真值 T = max(Y_vis, Y_ir) + CbCr_vis。'
       '下面两行是同一个中间帧的三种重建方式。' % (vf[L].name, vf[L + G].name),
       font=F(14), fill=MUTED)
d.line([(PAD, 88), (W - PAD, 88)], fill=GRID, width=1)

def to_img(t):
    return transforms.ToPILImage()(t[0].clamp(0, 1).cpu())


def badge(x, y, text, fg=WHITE, bg=(0, 0, 0, 158)):
    lay = Image.new('RGBA', (int(d.textlength(text, font=F(15, True))) + 20, 28), bg)
    out.paste(lay, (x, y), lay)
    ImageDraw.Draw(out).text((x + 10, y + 6), text, font=F(15, True), fill=fg)


for ri, row in enumerate(rows):
    y0 = TOP + ri * PITCH
    for ci, (title, sub, img, tag) in enumerate(row['panels']):
        x0 = PAD + ci * (CW + GAP)
        d.text((x0, y0), title, font=F(17, True), fill=INK)
        _tc = {'blend': RED, 'spy': AMBER, 'rife': (108, 108, 108), 'new': (18, 118, 74)}
        d.text((x0, y0 + 25), sub, font=F(13), fill=_tc.get(tag, MUTED))
        iy = y0 + HDR
        pil = to_img(img)
        if ri == 2:
            pil = pil.crop(BOX)
        out.paste(pil.resize((CW, CH), Image.LANCZOS), (x0, iy))
        d.rectangle([x0, iy, x0 + CW - 1, iy + CH - 1], outline=GRID, width=1)
        if ri == 0:
            badge(x0 + 10, iy + 10, ['t = 0.0', 't = 0.5', 't = 1.0'][ci],
                  fg=(255, 255, 255), bg=(20, 20, 20, 150))
        if tag == 'blend':
            d.rectangle([x0, iy, x0 + CW - 1, iy + CH - 1], outline=(210, 120, 120), width=2)
        if tag == 'rife':
            d.rectangle([x0, iy, x0 + CW - 1, iy + CH - 1], outline=(150, 150, 150), width=2)
        if tag == 'new':
            d.rectangle([x0, iy, x0 + CW - 1, iy + CH - 1], outline=(18, 128, 80), width=3)

d.text((PAD, TOP + PITCH * 3 + 4),
       '注：右两列用同一份 run_reg_v1 权重与冻结的 RIFE-4.9 光流，差别只在红外通道怎么来 —— 灰框是 aux_ir 解码器直接给，绿框是把两个红外端点用红外自己的流 warp 到 t=0.5 再平均。',
       font=F(13), fill=MUTED)

out.save(OUT)
print('wrote', OUT, out.size)
