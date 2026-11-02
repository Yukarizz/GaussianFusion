import sys, os
from pathlib import Path
import torch, yaml, kornia
from PIL import Image, ImageDraw
from torchvision import transforms
sys.path.insert(0, '.')
import models
os.environ['OVERFIT_REGRESS_OUT'] = '1'
VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')

def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)

video, L, G = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = 'cuda'
cfg = yaml.safe_load(open('configs/train/train-m3svd-reg.yaml'))
m = models.make(cfg['model']).to(dev)
sd = torch.load('save/run_reg_v1/epoch_2.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
m.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}, strict=False)
m.eval()
to_t = transforms.ToTensor()
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
vf = sorted((VID / video).glob('*.png'))
a, b = ld(vf[L]), ld(vf[L + G])
ia, ib = ld(IRDIR / video / vf[L].name), ld(IRDIR / video / vf[L + G].name)
g, ig = ld(vf[L + G // 2]), ld(IRDIR / video / vf[L + G // 2].name)
with torch.inference_mode():
    y = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
    y = y[0] if isinstance(y, tuple) else y
    T = ftgt(g, ig)
    bl = ftgt(0.5 * a + 0.5 * b, 0.5 * ia + 0.5 * ib)
W, H = 640, 480
cells = [('a left anchor', a), ('g GT middle', g), ('b right anchor', b),
         ('T fusion target', T), ('blend', bl), ('new model', y)]
cv = Image.new('RGB', (W * 3, (H + 20) * 2), 'white')
dr = ImageDraw.Draw(cv)
for i, (lab, x) in enumerate(cells):
    r, c = i // 3, i % 3
    cv.paste(transforms.ToPILImage()(x[0].clamp(0, 1).cpu()),
             (c * W, r * (H + 20) + 20))
    dr.text((c * W + 6, r * (H + 20) + 4), lab, fill='black')
out = Path('save/vis_one'); out.mkdir(parents=True, exist_ok=True)
cv.save(out / ('%s_L%d.png' % (video, L)))
print('saved', video, L)
