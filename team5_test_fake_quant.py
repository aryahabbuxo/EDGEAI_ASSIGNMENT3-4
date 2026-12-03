"""Tests for TODO 4 (fake_quant), run exactly as written in doorbell_gesture.ipynb.
Usage:  python team5_test_fake_quant.py
"""
import json, sys, numpy as np, torch

cells = [''.join(c['source']) for c in json.load(open('doorbell_gesture.ipynb'))['cells'] if c['cell_type'] == 'code']
ns = {'np': np, 'torch': torch}
for name in ('quantise_tensor', 'fake_quant'):
    exec(next(s for s in cells if s.startswith(f'def {name}(')), ns)
quantise_tensor, fake_quant = ns['quantise_tensor'], ns['fake_quant']

W = np.random.default_rng(5).normal(0, 0.1, (8, 20)).astype(np.float32)
checks = []
def check(name, ok): checks.append(bool(ok)); print(('PASS ' if ok else 'FAIL ') + name)

for bits in (8, 6, 4, 3, 2):
    x = torch.tensor(W, requires_grad=True)
    out = fake_quant(x, x.detach().abs().max(), bits)
    Wq, s = quantise_tensor(W, bits)
    check(f'{bits}-bit: forward equals quantise_tensor * scale', np.allclose(out.detach().numpy(), Wq * s, atol=1e-6))
    check(f'{bits}-bit: result stays float32', out.dtype == torch.float32)
    out.sum().backward()
    check(f'{bits}-bit: gradient passes straight through (all ones)', torch.all(x.grad == 1).item())

half = fake_quant(torch.tensor([0.5, -0.5, 1.0]), 1.0, 2)
check('halves round up like the board: 0.5 -> 1, -0.5 -> 0', half.tolist() == [1.0, 0.0, 1.0])
clip = fake_quant(torch.tensor([5.0, -5.0]), 1.0, 8)
check('values beyond maxabs are clipped to +-maxabs', np.allclose(clip.numpy(), [1.0, -1.0]))
zero = fake_quant(torch.zeros(3), torch.tensor(0.0), 8)
check('all-zero tensor gives zeros, not NaN', torch.all(zero == 0).item())

print(f'\n{sum(checks)}/{len(checks)} checks passed')
sys.exit(0 if all(checks) else 1)
