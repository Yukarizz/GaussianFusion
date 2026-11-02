"""Make DDP's static_graph switchable.

static_graph=True fixes the "module called several times per forward" reducer
error, but it assumes ONE forward per iteration. The temporal-consistency loss
renders two taus in the same iteration (two forwards, one backward), which
breaks the cached graph and surfaces as

    RuntimeError: one of the variables needed for gradient computation has been
    modified by an inplace operation: [torch.cuda.FloatTensor [730, 3]] ...

i.e. the covariance prior bank. Single-process backward is fine, so this is
DDP-only. With the encoder already split and find_unused_parameters on, plain
DDP is enough.
"""
import io

P = '/home/zeyang/code/GaussianFusion/train.py'
s = io.open(P, encoding='utf-8').read()

anchor = '        model = DDP(model, device_ids=[local_rank], static_graph=True)'
if 'DDP_STATIC_GRAPH' in s:
    print('already patched')
else:
    assert anchor in s, 'anchor missing'
    new = (
        "        # static_graph 假设每次迭代只有一次 forward。时序一致性损失要在\n"
        "        # 同一迭代里渲染两个 tau（两次 forward + 一次 backward），会让它的\n"
        "        # 图缓存错乱，表现为协方差字典 [730,3] 的 inplace 报错。\n"
        "        # 用 DDP_STATIC_GRAPH=0 关掉；encoder 已拆分，普通 DDP 也够用。\n"
        "        _static = os.environ.get('DDP_STATIC_GRAPH', '1') == '1'\n"
        "        model = DDP(model, device_ids=[local_rank], static_graph=_static)\n"
        "        if is_main_process():\n"
        "            log(f'DDP static_graph={_static}')\n"
    )
    s = s.replace(anchor, new.rstrip('\n'), 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('patched')

import ast
ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
