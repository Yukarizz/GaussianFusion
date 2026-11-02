import io
import ast

P = '/home/zeyang/code/GaussianFusion/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

old = "            color_shift=2.0):"
new = "            color_shift=2.0,\n            min_std_base=0.85):"
if 'min_std_base=0.85' in s:
    print('signature already ok')
elif old in s:
    s = s.replace(old, new, 1)
    io.open(P, 'w', encoding='utf-8').write(s)
    print('signature patched')
else:
    print('STILL NOT FOUND')

ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
for i, l in enumerate(io.open(P, encoding='utf-8').read().split(chr(10)), 1):
    if 'color_shift=2.0' in l or 'min_std_base' in l:
        print(i, l)
