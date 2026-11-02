"""Visual verdict, take two: crop on the object, not on flow noise.

Take one cropped on max |flow|, which landed on wind-blown grass and told us
nothing. The moving object is where the two anchors DISAGREE, so this version
crops on max mean |a - b| instead, and adds an amplified absolute-error map so
that the residual ghost is measurable by eye.

  row 1   visible left | visible right | GT middle | fusion target T | |a-b| (x4)
  row 2   double exposure | fres_v1 | ml2_v1 | oracle pick | |blend - GT| (x4)
  row 3   object crop 3x:  GT | double exposure | fres_v1 | ml2_v1 | oracle
  row 4   error map 3x:    |blend-GT| | |fres-GT| | |ml2-GT| | |orc-GT| (x4, grey)
"""
import sys, os, numpy as np, torch, yaml, kornia
sys.path.insert(0, '.')
from pathlib import Path
from PIL import Image, ImageDraw
from torchvision import transforms
import models
from models.gaussian_fusion import flow_warp

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
dev = torch.device('cuda')
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')
OUT = Path('save/vis_cmp2')
OUT.mkdir(parents=True, exist_ok=True)
G = 8
SEGS = [("1207_1712", 450), ("0115_1834", 225), ("0114_1551", 381),
        ("0114_1609", 815), ("0112_1732", 212)]
MODELS = [('fres_v1', 'save/run_fres_v1/epoch_3.pth', 'configs/train/train-m3svd-fres.yaml'),
          ('ml2_v1', 'save/run_ml2_v1/epoch_3.pth', 'configs/train/train-m3svd-ml2.yaml')]


def ftgt(v, i):
    vy, iy = kornia.color.rgb_to_ycbcr(v), kornia.color.rgb_to_ycbcr(i)
    return kornia.color.ycbcr_to_rgb(
        torch.cat([torch.max(vy[:, 0:1], iy[:, 0:1]), vy[:, 1:]], dim=1)).clamp(0, 1)


def load(ck, cf):
    cfg = yaml.safe_load(open(cf))
    m = models.make(cfg['model']).to(dev)
    sd = torch.load(ck, map_location='cpu')
    sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False); m.eval()
    return m


nets = [(nm, load(ck, cf)) for nm, ck, cf in MODELS]
npil = transforms.ToPILImage()
W, H, BS, S = 640, 480, 160, 3


def lab(img, text, bar=18):
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, img.width, bar], fill=(0, 0, 0))
    d.text((4, 4), text, fill=(255, 255, 255))
    return img


def amp(x, k=4.0):
    return (x.clamp(0, 1 / k) * k).repeat(1, 3, 1, 1)


for clip, L in SEGS:
    vf = sorted((VR / clip).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
    a, b = ld(vf[L]), ld(vf[L + G])
    ia, ib = ld(IRDIR / clip / vf[L].name), ld(IRDIR / clip / vf[L + G].name)
    g, ig = ld(vf[L + G // 2]), ld(IRDIR / clip / vf[L + G // 2].name)
    tau = 0.5
    tt = torch.tensor([tau], device=dev)
    with torch.inference_mode():
        bvis = (0.5 * a + 0.5 * b).clamp(0, 1)
        T = ftgt(g, ig)
        o = {nm: net(a, ia, b, ib, scale=(1.0, 1.0), tau=tt).clamp(0, 1) for nm, net in nets}
        sp = nets[0][1]
        f01 = sp.spynet(a, b); f10 = sp.spynet(b, a)
        c0 = ftgt(flow_warp(a, -tau * f01), flow_warp(ia, -tau * f01))
        c1 = ftgt(flow_warp(b, -(1 - tau) * f10), flow_warp(ib, -(1 - tau) * f10))
        e0 = (c0 - T).abs().mean(1, keepdim=True)
        e1 = (c1 - T).abs().mean(1, keepdim=True)
        orc = torch.where(e0 <= e1, c0, c1)
        # crop where the anchors disagree most = where the object actually moved
        d = (a - b).abs().mean(1, keepdim=True)
        pooled = torch.nn.functional.avg_pool2d(d, BS)
        idx = int(pooled.flatten().argmax().item())
        bh, bw = pooled.shape[2], pooled.shape[3]
        by, bx = (idx // bw) * BS, (idx % bw) * BS
        by = min(by, H - BS); bx = min(bx, W - BS)

    pil = lambda x: npil(x[0].clamp(0, 1).cpu())
    crop = lambda x: npil(torch.nn.functional.interpolate(
        x[:, :, by:by + BS, bx:bx + BS], scale_factor=S, mode='nearest')[0].clamp(0, 1).cpu())
    gmap = lambda x: npil(torch.nn.functional.interpolate(
        amp((x - g).abs().mean(1, keepdim=True))[:, :, by:by + BS, bx:bx + BS],
        scale_factor=S, mode='nearest')[0].cpu())

    row1 = [('vis left', pil(a), 0), ('vis right', pil(b), 0),
            ('GT middle', pil(g), 0), ('fusion target T', pil(T), 0),
            ('|left - right| x4', pil(amp((a - b).abs().mean(1, keepdim=True))), 4)]
    row2 = [('double exposure', pil(bvis), 0), ('fres_v1', pil(o['fres_v1']), 0),
            ('ml2_v1', pil(o['ml2_v1']), 0), ('oracle pick', pil(orc), 0),
            ('residual legend', None, 0)]
    row3 = [('GT 3x', crop(g), 0), ('blend 3x', crop(bvis), 0),
            ('fres 3x', crop(o['fres_v1']), 0), ('ml2 3x', crop(o['ml2_v1']), 0),
            ('oracle 3x', crop(orc), 0)]
    row4 = [('|blend-GT| 3x', gmap(bvis), 0), ('|fres-GT| 3x', gmap(o['fres_v1']), 0),
            ('|ml2-GT| 3x', gmap(o['ml2_v1']), 0), ('|oracle-GT| 3x', gmap(orc), 0),
            ('crop origin', None, 0)]

    CW = BS * S
    canvas = Image.new('RGB', (W * 5, 2 * (H + 18) + 2 * CW), (20, 20, 20))
    for i, (t, im, _) in enumerate(row1 + row2):
        if im is None:
            continue
        r, c = i // 5, i % 5
        canvas.paste(lab(im.resize((W, H)), t), (c * W, r * (H + 18)))
    y0 = 2 * (H + 18)
    for i, (t, im, _) in enumerate(row3 + row4):
        if im is None:
            continue
        r, c = i // 5, i % 5
        canvas.paste(lab(im, t), (c * CW, y0 + r * CW))
    p = OUT / ('%s_gap%d.png' % (clip, G))
    canvas.save(p)
    print('saved %s  crop@(%d,%d)' % (p, bx, by), flush=True)
