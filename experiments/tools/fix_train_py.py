import io
import re
import ast

P = '/home/zeyang/code/GaussianFusion/train.py'
s = io.open(P, encoding='utf-8').read()

lines = s.split(chr(10))
out = []
fixed = False
for l in lines:
    if 'args.epochs is not None' in l and 'config[' not in l:
        indent = l[:len(l) - len(l.lstrip())]
        out.append(indent + 'if args.epochs is not None:')
        out.append(indent + "    config['epochs'] = args.epochs")
        fixed = True
    elif 'config[' in l and 'epochs' in l and 'args.epochs' in l and ':' not in l.split('=')[0][-1:]:
        pass  # handled below
    else:
        out.append(l)

s = chr(10).join(out)
io.open(P, 'w', encoding='utf-8').write(s)
print('rewrote' if fixed else 'nothing to rewrite')

ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
for i, l in enumerate(io.open(P, encoding='utf-8').read().split(chr(10)), 1):
    if 'args.epochs' in l:
        print(i, repr(l))
