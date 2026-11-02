"""Side-by-side of the four routings on the bus window, cropped and enlarged."""
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
BOX = (300, 150, 640, 420)
SCALE = 1.6
CW, CH = int((BOX[2] - BOX[0]) * SCALE), int((BOX[3] - BOX[1]) * SCALE)
PAD, GAP, HDR, FOOT = 18, 14, 46, 86

items = [
    ('真值 T = max(Y_vis, Y_ir) + CbCr_vis', 'save/gq_gtT.png', '#2C2C2A'),
    ('纯高斯渲染  output = render(...)', 'save/q_gauss.png', '#993C1D'),
    ('warp 平均 + 残差头  base + res', 'save/q_warpavg.png', '#185FA5'),
    ('当前路线  maxY(aux_vis, ir_mid)', 'save/q_regress.png', '#2F6B4F'),
]

W = PAD * 2 + CW * 2 + GAP
H = PAD * 2 + (HDR + CH) * 2 + GAP + FOOT
canvas = Image.new('RGB', (W, H), '#FFFFFF')
d = ImageDraw.Draw(canvas)


def F(sz, bold=False):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


for i, (label, path, color) in enumerate(items):
    r, c = i // 2, i % 2
    x = PAD + c * (CW + GAP)
    y = PAD + r * (HDR + CH + GAP)
    im = Image.open(path).convert('RGB').crop(BOX).resize((CW, CH), Image.LANCZOS)
    canvas.paste(im, (x, y + HDR))
    d.rectangle([x, y + HDR, x + CW - 1, y + HDR + CH - 1], outline='#D3D1C7', width=1)
    d.text((x + 2, y + 12), label, font=F(19, True), fill=color)

ty = PAD + (HDR + CH) * 2 + GAP + 8
d.text((PAD, ty), '窗口 1230_1154，端点 000369 → 000377，t = 0.5。',
       font=F(16), fill='#5F5E5A')
d.text((PAD, ty + 26), '纯高斯渲染的几何是对的（车轮只有一个、位置贴着真值），但色彩塌陷、锐度只有真值的 17%。',
       font=F(16), fill='#993C1D')

canvas.save('gauss_vs_others.png')
print('wrote gauss_vs_others.png', canvas.size)
