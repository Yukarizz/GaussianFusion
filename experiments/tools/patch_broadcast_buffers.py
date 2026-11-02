"""DDP: disable buffer broadcasting.

`gau_dict` (the 730x3 covariance prior bank) is a registered buffer, and DDP's
BroadcastBuffers hook does an in-place broadcast of every buffer at the *start of
each forward*. With two forwards per iteration (tau and tau2) the version
counter advances twice, so the backward of the first forward sees

    RuntimeError: one of the variables needed for gradient computation has been
    modified by an inplace operation: [torch.FloatTensor [730, 3]] is at
    version 3; expected version 2

Single-process runs are unaffected, which is exactly what we observed.

All buffers here are deterministic constructions (gau_dict from a fixed grid,
background lazily built the same way on every rank) and EDSR runs with bn=False,
so broadcasting them is unnecessary.
"""
import io

P = '/home/zeyang/code/GaussianFusion/train.py'
s = io.open(P, encoding='utf-8').read()

old = "        model = DDP(model, device_ids=[local_rank], static_graph=_static)"
if 'broadcast_buffers' in s:
    print('already patched')
else:
    assert old in s, 'anchor missing'
    new = (
        "        # broadcast_buffers 会在每次 forward 开头原地广播所有 buffer，\n"
        "        # 而 gau_dict(730x3 先验字典)正是 buffer：两次 forward 会让版本号\n"
        "        # 前进两次，第一次 forward 的 backward 就报 inplace 错误。\n"
        "        # 这些 buffer 都是确定性构造（gau_dict 固定网格、background 惰性\n"
        "        # 同法生成），且 EDSR 用 bn=False，无需广播。\n"
        "        model = DDP(model, device_ids=[local_rank], static_graph=_static,\n"
        "                    broadcast_buffers=False)"
    )
    s = s.replace(old, new, 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('patched')

import ast
ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
