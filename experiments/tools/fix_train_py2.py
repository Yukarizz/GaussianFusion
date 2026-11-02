import io
import ast

P = '/home/zeyang/code/GaussianFusion/train.py'
s = io.open(P, encoding='utf-8').read()

if "config['epochs'] = args.epochs" in s:
    print('already present')
else:
    lines = s.split(chr(10))
    out = []
    done = False
    for l in lines:
        out.append(l)
        if l.strip() == "config['batch_size'] = args.batch_size":
            indent = l[:len(l) - len(l.lstrip())]
            out.append(indent + 'if args.epochs is not None:')
            out.append(indent + "    config['epochs'] = args.epochs")
            done = True
    assert done, 'anchor line not found'
    io.open(P, 'w', encoding='utf-8').write(chr(10).join(out))
    print('inserted')

ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
for i, l in enumerate(io.open(P, encoding='utf-8').read().split(chr(10)), 1):
    if 'args.epochs' in l or 'args.batch_size' in l:
        print(i, repr(l))
