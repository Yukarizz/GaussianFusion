import io
import ast

P = '/home/zeyang/code/GaussianFusion/models/gaussian_fusion.py'
s = io.open(P, encoding='utf-8').read()

REPL = [
    ("cov_all = (weights.t() @ self.gau_dict).reshape(bs, n_gaussians, 3)",
     "cov_all = (weights.t() @ self.gau_dict).reshape(bs, n_gaussians, 3) * self.cov_scale"),
    ("covariance = (weights.t() @ self.gau_dict).reshape(bs, n_gaussians, 3)",
     "covariance = (weights.t() @ self.gau_dict).reshape(bs, n_gaussians, 3) * self.cov_scale"),
    ("cov_tau = weights @ self.gau_dict.to(dtype=weights.dtype)",
     "cov_tau = weights @ self.gau_dict.to(dtype=weights.dtype) * self.cov_scale"),
]
for a, b in REPL:
    if b in s:
        print('already:', a[:40])
        continue
    if a in s:
        s = s.replace(a, b, 1)
        print('patched:', a[:50])
    else:
        print('NOT FOUND:', a[:50])

io.open(P, 'w', encoding='utf-8').write(s)
ast.parse(io.open(P, encoding='utf-8').read())
print('SYNTAX OK')
