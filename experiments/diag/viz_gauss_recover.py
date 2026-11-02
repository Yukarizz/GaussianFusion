"""Before / after training the render head, against the fused target."""
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
BOX = (300, 150, 640, 420)
S = 1.35
CW, CH = int((BOX[2] - BOX[0]) * S), int((BOX[3] - BOX[1]) * S)
PAD, GAP, HDR, FOOT = 18, 14, 48, 96

items = [
    ('真值 T', 'save/gq_gtT.png', '#2C2C2A', '融合目标'),
    ('高斯渲染 · 训练前', 'save/q_gauss.png', '#993C1D', 'PSNR 13.5 · 锐度 0.17'),
    ('高斯渲染 · 训 400 步后', 'save/of_0.png', '#2F6B4F', 'PSNR 26.0 · 锐度 0.84'),
]

W = PAD * 2 + CW * 3 + GAP * 2
H = PAD * 2 + HDR + CH + FOOT
canvas = Image.new('RGB', (W, H), '#FFFFFF')
d = ImageDraw.Draw(canvas)
F = lambda sz: ImageFont.truetype(FONT, sz)

for i, (label, path, color, sub) in enumerate(items):
    x = PAD + i * (CW + GAP)
    im = Image.open(path).convert('RGB').crop(BOX).resize((CW, CH), Image.LANCZOS)
    canvas.paste(im, (x, PAD + HDR))
    d.rectangle([x, PAD + HDR, x + CW - 1, PAD + HDR + CH - 1], outline='#D3D1C7', width=1)
    d.text((x + 2, PAD + 8), label, font=F(19), fill=color)
    d.text((x + 2, PAD + 30), sub, font=F(15), fill='#888780')

ty = PAD + HDR + CH + 14
d.text((PAD, ty), '只训练颜色头 conv_color + 残差头 res_head，共 0.53M 参数，400 步，4 个窗口。',
       font=F(16), fill='#5F5E5A')
d.text((PAD, ty + 26), '几何由高斯渲染决定（车轮一个、位置贴真值），训练只负责把它变成一张正确的图。',
       font=F(16), fill='#5F5E5A')
d.text((PAD, ty + 52), '这是过拟合，不代表泛化。它证明的是：架构有能力，之前的失败来自监督方式。',
       font=F(16), fill='#993C1D')

canvas.save('gauss_recover.png')
print('wrote gauss_recover.png', canvas.size)
