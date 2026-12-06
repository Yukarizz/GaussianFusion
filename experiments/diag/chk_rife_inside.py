"""Do the flows the model uses equal the ones m.rife(...) returns outside?"""
import sys
import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
sys.path.insert(0, '.')
from demo_fusion import load_model
from eval_tau import path as dpath

to_t = T.ToTensor()
m = load_model('save/run_scratch_hyp035/epoch_30.pth',
               'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()
s, t, gap = '1230_1154', 334, 8
a0, a1 = t - gap // 2, t + gap // 2
ld = lambda mod, i: to_t(Image.open(dpath(s, mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', a0), ld('vis', a1), ld('ir', a0), ld('ir', a1)
tau_t = torch.full((1,), 0.5, device='cuda')

rec = []
inner = m.rife
orig_fwd = inner.forward

def spy_forward(*a, **kw):
    out = orig_fwd(*a, **kw)
    if isinstance(out, (tuple, list)) and len(out) >= 2 and torch.is_tensor(out[0]):
        rec.append(dict(shape=tuple(out[0].shape),
                        f01=out[0].detach().float().clone(),
                        f10=out[1].detach().float().clone(),
                        kw=list(kw.keys())))
    return out

inner.forward = spy_forward

with torch.inference_mode():
    my = inner(v0, v1, tau_t)
    myf01, myf10 = my[0].float(), my[1].float()
    m.arm_flow_selfsup()
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
inner.forward = orig_fwd

print('recorded rife calls:', len(rec))
for k, r in enumerate(rec[:4]):
    same = ''
    if r['f01'].shape == myf01.shape:
        same = ' ncc %.4f' % float(torch.corrcoef(torch.stack(
            [r['f01'].flatten(), myf01.flatten()]))[0, 1])
    print('  #%d shape %s kw %s | |f01| %.3f |f10| %.3f%s'
          % (k, r['shape'], r['kw'], float(r['f01'].abs().mean()),
             float(r['f10'].abs().mean()), same))
print('outside      shape %s        | |f01| %.3f |f10| %.3f'
      % (tuple(myf01.shape), float(myf01.abs().mean()), float(myf10.abs().mean())))
