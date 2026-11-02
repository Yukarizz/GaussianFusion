"""Two fixes so DDP can actually run:

1. The learnable temperature scalars are not referenced when the temperature is
   disabled (temp <= 0 -> legacy branch), so they never receive a gradient and
   DDP refuses to start.  Freeze them in that case.

2. The encoder body is SHARED between the visible and the infrared branch
   (self.encoder_body is called twice per forward).  With
   find_unused_parameters=False DDP then trips over
   "Expected to have finished reduction in the prior iteration".
   Enable unused-parameter detection (the auto-bucket walk is a few % slower
   but correct) and let DDP skip the parameters that genuinely get no grad.
"""
import io
import ast

ROOT = '/home/zeyang/code/GaussianFusion'

# ---- 1) freeze the temperature scalars when they are switched off --------
P = f'{ROOT}/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()
anchor = ("        self.cov_temperature = nn.Parameter(torch.tensor(float(cov_temperature)))\n"
          "        self.cra_temperature = nn.Parameter(torch.tensor(float(cra_temperature)))")
if 'frozen_when_disabled' not in s:
    if anchor in s:
        add = (anchor
               + "\n        # 温度<=0 时走 legacy 分支，这两个 Parameter 根本不会被引用 -> 无梯度\n"
               + "        # -> DDP 启动即报错。关掉时冻结它们。\n"
               + "        if float(cov_temperature) <= 0:\n"
               + "            self.cov_temperature.requires_grad_(False)\n"
               + "        if float(cra_temperature) <= 0:\n"
               + "            self.cra_temperature.requires_grad_(False)")
        s = s.replace(anchor, add, 1)
        io.open(P, 'w', encoding='utf-8').write(s)
        print('temperature params frozen when disabled')
    else:
        print('TEMPERATURE ANCHOR NOT FOUND')
ast.parse(io.open(P, encoding='utf-8').read())
print('model SYNTAX OK')

# ---- 2) DDP: enable unused-parameter detection --------------------------
P = f'{ROOT}/train.py'
s = io.open(P, encoding='utf-8').read()
old = "        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)"
new = ("        # encoder_body 被 vis/ir 两个分支共享调用，find_unused_parameters=False\n"
       "        # 会在第二个 iteration 报 \"Expected to have finished reduction\"。\n"
       "        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)")
if new in s:
    print('DDP already patched')
elif old in s:
    s = s.replace(old, new, 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('DDP patched')
else:
    print('DDP PATTERN NOT FOUND')
ast.parse(io.open(P, encoding='utf-8').read())
print('train.py SYNTAX OK')
