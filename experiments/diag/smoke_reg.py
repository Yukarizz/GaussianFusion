import os
os.environ['OVERFIT_REGRESS_OUT'] = '1'
import sys
import torch
import yaml
from PIL import Image
from pathlib import Path
from torchvision import transforms

sys.path.insert(0, '.')
import models
import kornia
from train import FusionLoss, LapLoss

dev = 'cuda'
to_t = transforms.ToTensor()
VR = Path('data/M3SVD/test/visible_Enhance')
IR = Path('data/M3SVD/test/infrared_Enhance')

cfg = yaml.safe_load(open('configs/train/train-m3svd-fres.yaml'))
m = models.make(cfg['model']).to(dev)
sd = torch.load('save/run_fres_v1/epoch_3.pth', map_location='cpu')
sd = sd['model'] if isinstance(sd, dict) and 'model' in sd else sd
sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
print('missing', len(m.load_state_dict(sd, strict=False).missing_keys))
m.train()

clip, L, G = '1207_1712', 450, 8
vf = sorted((VR / clip).glob('*.png'))
ld = lambda p: to_t(Image.open(p).convert('RGB')).unsqueeze(0).to(dev)
a, b = ld(vf[L]), ld(vf[L + G])
ia, ib = ld(IR / clip / vf[L].name), ld(IR / clip / vf[L + G].name)
g, ig = ld(vf[L + G // 2]), ld(IR / clip / vf[L + G // 2].name)

out = m(a, ia, b, ib, scale=(1.0, 1.0), tau=torch.tensor([0.5], device=dev))
print('out', tuple(out.shape), float(out.mean()), float(out.std()))
print('regress flag', m._temporal_stats.get('regress_out'))

crit = FusionLoss(lambda_int=1.0, lambda_lap=1.0, lambda_color=1.0,
                  lambda_grad=2.0, lambda_aux_vis=1.0, lambda_aux_ir=1.0)
loss, d = crit(out, g, ig, aux_outputs=m._aux_outputs)
print('loss %.4f' % float(loss))
for k in ('loss_int', 'loss_lap', 'loss_color', 'loss_grad', 'loss_aux_vis', 'loss_aux_ir'):
    if k in d:
        print('  %-12s %.4f' % (k, d[k]))
loss.backward()
gn = 0.0
for n, p in m.named_parameters():
    if p.grad is not None and (('aux' in n) or ('decoder' in n) or ('temporal' in n)):
        gn += float(p.grad.abs().mean())
print('grad mass on aux/temporal params: %.6f' % gn)

# AMP sanity: the pyramid uses conv2d/f.interpolate, check half precision too
with torch.autocast('cuda', dtype=torch.float16):
    lp = LapLoss(channels=3)(out.half().float(), g.half().float())
print('lap fp16-input value %.4f' % float(lp))
print('SMOKE OK')
