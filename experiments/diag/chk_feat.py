import sys, torch
sys.path.insert(0, '.')
from demo_fusion import load_model
from eval_tau import path as dpath
import torchvision.transforms as T
from PIL import Image
to_t = T.ToTensor()
m = load_model('save/run_scratch_hyp035/epoch_30.pth',
               'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()
print('type', type(m).__name__)
rec = {}
orig = m.encode
def spy(a, b):
    o = orig(a, b)
    rec['in'] = tuple(a.shape); rec['out'] = tuple(o[0].shape)
    return o
m.encode = spy
ld = lambda mod, i: to_t(Image.open(dpath('1230_1154', mod, i)).convert('RGB')).unsqueeze(0).cuda()
v0, v1, i0, i1 = ld('vis', 330), ld('vis', 338), ld('ir', 330), ld('ir', 338)
m.arm_flow_selfsup()
with torch.inference_mode():
    m(v0, i0, v1, i1, scale=(1.0, 1.0), tau=0.5)
print('encode in', rec.get('in'), '-> feat', rec.get('out'))
print('flow_fill', getattr(m, 'flow_fill', None), 'residual_flow', getattr(m, 'residual_flow', None),
      'warp_residual', getattr(m, 'warp_residual', None), 'tri_du_mode', getattr(m, 'tri_du_mode', None))
