"""Give the infrared branch its own encoder body.

self.encoder_body was called twice per forward (visible branch and infrared
branch).  DDP's reducer marks a parameter "ready" once per use, so a shared
module makes the backward pass fail with

    RuntimeError: Expected to mark a variable ready only once.

DDP fundamentally does not support one module being invoked several times in a
single forward with the same parameters.  The clean fix is to stop sharing the
weights: each modality gets its own body (the heads were already separate).

Parameter count grows from ~3.44M to ~4.9M; the change does not touch the
colour head / renderer, so the validated colour_shift + min_std findings hold.
"""
import io
import ast

P = '/home/zeyang/code/GaussianFusion/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

old_init = "        self.encoder_body = models.make(encoder_spec)"
new_init = ("        self.encoder_body = models.make(encoder_spec)\n"
            "        # 红外分支用独立 encoder 权重：encoder_body 若被 vis/ir 两个分支共享调用，\n"
            "        # DDP 的 reducer 会把同一参数标记 ready 两次 -> backward 报\n"
            "        # \"Expected to mark a variable ready only once\"。\n"
            "        self.encoder_body_ir = models.make(encoder_spec)")
if 'encoder_body_ir' in s:
    print('already patched')
else:
    if old_init in s:
        s = s.replace(old_init, new_init, 1)
        print('init patched')
    else:
        print('INIT ANCHOR NOT FOUND')

old_fwd = ("        feat_vis = self.encoder_body(f_vis)  # [B, 64, H, W]\n"
           "        feat_ir = self.encoder_body(f_ir)    # [B, 64, H, W]")
new_fwd = ("        feat_vis = self.encoder_body(f_vis)      # [B, 64, H, W]\n"
           "        feat_ir = self.encoder_body_ir(f_ir)    # [B, 64, H, W]")
if new_fwd in s:
    print('forward already patched')
elif old_fwd in s:
    s = s.replace(old_fwd, new_fwd, 1)
    print('forward patched')
else:
    print('FORWARD ANCHOR NOT FOUND')

io.open(P, 'w', encoding='utf-8').write(s)
ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
for i, l in enumerate(io.open(P, encoding='utf-8').read().split(chr(10)), 1):
    if 'encoder_body' in l:
        print(i, l.strip())
