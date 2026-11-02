"""Is RIFE's blend mask actually informative on infrared pairs?

If it sat at 0.5 it would be identical to the plain average and the whole idea
is dead. Check the spread, and how much of the frame is strongly one-sided.
"""
import json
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
rf = RifeFlow('/home/zeyang/vfi/rife49.onnx', scale=0.5).to(dev).eval()

ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
VID = Path('data/M3SVD/test/visible_Enhance')
IRDIR = Path('data/M3SVD/test/infrared_Enhance')

WINS = [('1230_1154', 368), ('0117_1620', 80)]
ref = json.loads(Path('save/clean_motion.json').read_text())
for x in ref['per'][:12]:
    k = (x['clip'], x['L'])
    if k not in WINS:
        WINS.append(k)

print('%-11s %4s %3s  %s' % ('clip', 'L', 'mod', 'min   mean  max   std   | <0.2   >0.8   |m-.5|>.3'))
for clip, L in WINS:
    vf = sorted((VID / clip).glob('*.png'))
    ia = ld(IRDIR / clip / vf[L].name)
    ib = ld(IRDIR / clip / vf[L + G].name)
    va = ld(vf[L])
    vb = ld(vf[L + G])
    with torch.inference_mode():
        _, _, mk = rf(ia, ib, torch.tensor([TAU], device=dev), return_mask=True)
        _, _, mv = rf(va, vb, torch.tensor([TAU], device=dev), return_mask=True)
    for tag, t in (('ir', mk), ('vis', mv)):
        print('%-11s %4d %3s  %5.3f %5.3f %5.3f %5.3f | %5.3f %5.3f %5.3f' % (
            clip, L, tag, t.min(), t.mean(), t.max(), t.std(),
            (t < 0.2).float().mean(), (t > 0.8).float().mean(),
            ((t - 0.5).abs() > 0.3).float().mean()))
print('mask shape', tuple(mk.shape), '-> input', tuple(ia.shape))
