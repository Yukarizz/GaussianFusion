"""Make the model DDP-safe for torch 1.13.

The architecture reuses the same modules many times inside one forward
(encoder runs 16x for the different tau branches, the multiscale offset head
is shared across pyramid levels, ...).  DDP's default reducer marks a
parameter "ready" once per use, so it dies with

    RuntimeError: Expected to mark a variable ready only once.

PyTorch's supported answer for a static graph like this is
DDP(static_graph=True).  That in turn requires every registered parameter to
take part in the graph, so the genuinely dead parameters have to be excluded:

  * conv_offset     - the base-offset head; unused when multiscale_offset is on
  * conv_color_full - only used when full_res_color is true

They are frozen (requires_grad=False) rather than deleted, so the rest of the
code keeps working and the forward pass is unchanged.
"""
import io
import ast

ROOT = '/home/zeyang/code/GaussianFusion'

# ---- model: freeze the dead heads ---------------------------------------
P = f'{ROOT}/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

anchor = "        self.cov_temperature = nn.Parameter(torch.tensor(float(cov_temperature)))"
if 'DEAD_HEADS_FROZEN' not in s:
    if anchor in s:
        s = s.replace(
            anchor,
            "        # DEAD_HEADS_FROZEN: 这两个头在当前配置下不进计算图（grad is None），\n"
            "        # DDP(static_graph=True) 要求所有注册参数都参与图 -> 冻结它们。\n"
            "        for _dead in (getattr(self, 'conv_offset', None),\n"
            "                     getattr(self, 'conv_color_full', None)):\n"
            "            if _dead is not None:\n"
            "                for _p in _dead.parameters():\n"
            "                    _p.requires_grad_(False)\n"
            + anchor,
            1)
        io.open(P, 'w', encoding='utf-8').write(s)
        print('dead heads frozen')
    else:
        print('MODEL ANCHOR NOT FOUND')
ast.parse(io.open(P, encoding='utf-8').read())
print('model SYNTAX OK')

# ---- train.py: static_graph ---------------------------------------------
P = f'{ROOT}/train.py'
s = io.open(P, encoding='utf-8').read()
old = ("        # encoder_body 被 vis/ir 两个分支共享调用，find_unused_parameters=False\n"
       "        # 会在第二个 iteration 报 \"Expected to have finished reduction\"。\n"
       "        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)")
new = ("        # 这个模型在一次 forward 里会反复调用同一批模块（encoder 跑 16 次：多个 tau\n"
       "        # 分支；multiscale offset 头跨层共享）。DDP 默认 reducer 每次使用都会把\n"
       "        # 参数标记一次 ready -> \"Expected to mark a variable ready only once\"。\n"
       "        # static_graph=True 是 PyTorch 1.12+ 为这种静态图提供的官方解法。\n"
       "        model = DDP(model, device_ids=[local_rank], static_graph=True)")
if new in s:
    print('DDP already static_graph')
elif old in s:
    s = s.replace(old, new, 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('DDP set to static_graph=True')
else:
    print('DDP PATTERN NOT FOUND')
ast.parse(io.open(P, encoding='utf-8').read())
print('train.py SYNTAX OK')
for i, l in enumerate(io.open(P, encoding='utf-8').read().split(chr(10)), 1):
    if 'DDP(' in l:
        print(i, l.strip())
