import sys, torch
sys.path.insert(0, '.')
from demo_fusion import load_model
m = load_model('save/run_scratch_hyp035/epoch_30.pth',
               'configs/train/train-m3svd-tri-hyp035-e30.yaml', 'cuda').eval()
print('tri built at load:', m.tri is not None)
print('tri_module flag  :', getattr(m, 'tri_module', None))
if m.tri is not None:
    print('bff.gate', float(m.tri.bff.gate), 'bfec.gate', float(m.tri.bfec.gate))
