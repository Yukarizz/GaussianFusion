"""Side-by-side visual grid: GT / blend / warpT base / each checkpoint, over tau.

The numbers can say "sharpness +10%" but only the picture says whether the car
body still looks semi-transparent. Rows = methods, columns = tau, all crops use
the same window so the motion is directly comparable.
"""
import sys, os, argparse, torch, yaml
sys.path.insert(0, ".")
import torch.nn.functional as F
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
import models
from warp_utils import flow_warp

ap = argparse.ArgumentParser()
ap.add_argument('--clips', default='1207_1712:450,0112_1732:212')
ap.add_argument('--taus', default='0.25,0.5,0.75')
ap.add_argument('--step', type=int, default=8)
ap.add_argument('--crop', type=int, default=200)
ap.add_argument('--scale', type=float, default=2.6)
ap.add_argument('--out', default='save/diag/sbs.png')
ap.add_argument('--win', default='', help='y0,x0 forced window (skip motion search)')
ap.add_argument('--oracle', action='store_true',
                help='append a per-pixel oracle-pick row (upper bound for selection)')
ap.add_argument('--models', default=(
    'save/run_tc_v1/epoch_20.pth:configs/train/train-m3svd-fusion.yaml:tc_v1,'
    'save/run_res_v1/epoch_6.pth:configs/train/train-m3svd-res.yaml:res_v1,'
    'save/run_sel2_v1/epoch_3.pth:configs/train/train-m3svd-sel2.yaml:sel2_v1'))
args = ap.parse_args()

dev = 'cuda'
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')
CW = CH = args.crop
S = args.scale


def load(cfg_path, ckpt):
    cfg = yaml.safe_load(open(cfg_path))
    m = models.make(cfg['model']).to(dev)
    d = torch.load(ckpt, map_location='cpu')
    sd = d['model'] if isinstance(d, dict) and 'model' in d else d
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
    m.load_state_dict(sd, strict=False)
    m.eval()
    return m


specs = []
for s in args.models.split(','):
    parts = s.split(':')
    specs.append((parts[2], parts[0], parts[1]))

flow_model = load('configs/train/train-m3svd-res.yaml', 'save/run_res_v1/epoch_6.pth')
loaded = [(nm, load(cf, cp)) for nm, cp, cf in specs]

taus = [float(x) for x in args.taus.split(',')]
rows = ['GT', 'blend', 'warpT'] + [nm for nm, _ in loaded]
if args.oracle:
    rows.append('oracle')

def _font(sz):
    try:
        import matplotlib.font_manager as fm
        return ImageFont.truetype(fm.findfont('DejaVu Sans'), sz)
    except Exception:
        return ImageFont.load_default()

font = _font(20)
tfont = _font(17)
tw, th = int(CW * S), int(CH * S)
LAB = 104
imgs = {}


def to_pil(x):
    a = (x.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
    return Image.fromarray(a).resize((tw, th), Image.LANCZOS)


def maxy(v, i):
    return flow_model._maxy_fuse(v, i)


def lum(x):
    return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]


for cspec in args.clips.split(','):
    v, L = cspec.split(':')
    L = int(L)
    f = sorted((VR / v).glob('*.png'))
    ld = lambda p: to_t(Image.open(p).convert('RGB'))

    A = ld(f[L]); B = ld(f[L + args.step])
    IA = ld(IR / v / f[L].name); IB = ld(IR / v / f[L + args.step].name)

    # motion window chosen once, at tau=0.5, and reused for every column
    G5 = ld(f[L + args.step // 2])
    if args.win:
        y0, x0 = [int(t) for t in args.win.split(',')]
    else:
        mo = (G5 - 0.5 * (A + B)).abs().mean(dim=0, keepdim=True)
        sm = F.conv2d(mo[None], torch.ones(1, 1, CH // 8, CW // 8))
        idx = sm.flatten().argmax().item()
        cy, cx = divmod(idx, sm.shape[-1])
        y0 = int(min(max(cy * 8 - CH // 2, 0), mo.shape[-2] - CH))
        x0 = int(min(max(cx * 8 - CW // 2, 0), mo.shape[-1] - CW))

    print('%s window y=%d x=%d' % (v, y0, x0))
    grid = Image.new('RGB', (LAB + tw * len(taus), th * len(rows)), (18, 18, 20))
    dr = ImageDraw.Draw(grid)

    for ci, tq in enumerate(taus):
        lt = int(round(args.step * tq))
        G = ld(f[L + lt]).cuda()[None]
        Ac = A.cuda()[None]; Bc = B.cuda()[None]
        IAc = IA.cuda()[None]; IBc = IB.cuda()[None]
        sl = (slice(None), slice(None), slice(y0, y0 + CH), slice(x0, x0 + CW))

        with torch.inference_mode():
            f01 = flow_model.spynet(Ac, Bc)
            f10 = flow_model.spynet(Bc, Ac)
            W0 = flow_warp(Ac, -tq * f01); WN = flow_warp(Bc, -(1.0 - tq) * f10)
            I0 = flow_warp(IAc, -tq * f01); IN = flow_warp(IBc, -(1.0 - tq) * f10)
            base = maxy(0.5 * (W0 + WN), 0.5 * (I0 + IN))
            blend = 0.5 * (Ac + Bc)
            tau = torch.tensor([tq], device=dev)
            outs = {nm: m(Ac, IAc, Bc, IBc, scale=(1.0, 1.0), tau=tau).clamp(0, 1)
                    for nm, m in loaded}

        panels = {'GT': G, 'blend': blend, 'warpT': base}
        panels.update(outs)
        if args.oracle:
            # per-pixel best-endpoint pick, judged against the training target's
            # luma -- this is the ceiling any selection rule could reach.
            IG = ld(IR / v / f[L + lt].name).cuda()[None]
            v0f = maxy(W0, I0); v1f = maxy(WN, IN)
            Ty = torch.max(lum(G), lum(IG))
            e0 = (lum(v0f) - Ty).abs(); e1 = (lum(v1f) - Ty).abs()
            panels['oracle'] = torch.where(e0 <= e1, v0f, v1f)
        for ri, rn in enumerate(rows):
            grid.paste(to_pil(panels[rn][sl]), (LAB + ci * tw, ri * th))

    for ri, rn in enumerate(rows):
        col = (255, 220, 120) if rn in ('GT', 'warpT') else (230, 230, 230)
        dr.text((8, ri * th + th // 2 - 10), rn, fill=col, font=font)
    for ci, tq in enumerate(taus):
        dr.text((LAB + ci * tw + 8, 6), 'tau=%.2f' % tq, fill=(255, 255, 255), font=tfont)

    out = Path(args.out.replace('.png', '_%s.png' % v))
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out)
    print('wrote', out)
