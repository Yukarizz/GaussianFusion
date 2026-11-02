"""Make DDP actually use one GPU per rank.

setup_distributed() hard-coded torch.cuda.set_device(0) and the device was
always cuda:0, so with torchrun --nproc_per_node=2 every rank would land on
physical GPU 0.  Now the rank's LOCAL_RANK selects the device.

Also keeps the single-GPU path untouched.
"""
import io
import ast

P = '/home/zeyang/code/GaussianFusion/train.py'
s = io.open(P, encoding='utf-8').read()

# 1) setup_distributed -> return local_rank and bind the right GPU
old = """    if 'RANK' in os.environ:
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(0)  # Each process should see only 1 GPU
        return 0
    return 0"""
new = """    if 'RANK' in os.environ:
        dist.init_process_group(backend='nccl')
        # 每个 rank 绑定自己的那张卡（否则多进程会全部挤在物理 0 号卡上）
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        return local_rank
    return 0"""
if old in s:
    s = s.replace(old, new, 1)
    print('setup_distributed patched')
else:
    print('setup_distributed pattern not found')

# 2) device selection
old = "    device = torch.device('cuda', 0)"
new = ("    device = torch.device('cuda', local_rank if dist.is_initialized() else 0)")
if old in s:
    s = s.replace(old, new, 1)
    print('device patched')
else:
    print('device pattern not found')

# 3) DDP wrapper
old = "        model = DDP(model, device_ids=[0], find_unused_parameters=False)"
new = ("        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)")
if old in s:
    s = s.replace(old, new, 1)
    print('DDP wrapper patched')
else:
    print('DDP wrapper pattern not found')

io.open(P, 'w', encoding='utf-8').write(s)
ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
for i, l in enumerate(io.open(P, encoding='utf-8').read().split(chr(10)), 1):
    if 'local_rank' in l or 'device = torch.device' in l or 'DDP(' in l:
        print(i, l.strip())
