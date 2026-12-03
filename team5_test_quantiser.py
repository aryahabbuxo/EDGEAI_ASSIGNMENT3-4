"""Team 5 (Edgy) - Assignments 3 & 4 - unit tests for Arya's TODO 1-3.
Runs the TODO functions exactly as written in doorbell_gesture.ipynb (no copy to drift).
Usage:  python team5_test_quantiser.py
"""
import json, sys, numpy as np

nb = json.load(open('doorbell_gesture.ipynb'))
ns = {'np': np}
for i in (8, 11, 14):                       # cells holding TODO 1, 2a/2b, 3
    exec(''.join(nb['cells'][i]['source']), ns)
quantise_tensor, calibrate, quantise, quantise_input, int_forward = (
    ns[k] for k in ('quantise_tensor', 'calibrate', 'quantise', 'quantise_input', 'int_forward'))

rng = np.random.default_rng(5)
W = rng.normal(0, 0.1, (8, 20)).astype(np.float32)
checks = []
def check(name, ok): checks.append((name, bool(ok))); print(('PASS ' if ok else 'FAIL ') + name)

# ---- TODO 1
for bits in (8, 6, 4, 3, 2):
    Wq, s = quantise_tensor(W, bits); qmax = 2 ** (bits - 1) - 1
    check(f'{bits}-bit: int8 dtype, range +-{qmax}', Wq.dtype == np.int8 and np.abs(Wq.astype(int)).max() <= qmax)
    check(f'{bits}-bit: largest |W| maps to qmax', np.abs(Wq).max() == qmax)
    check(f'{bits}-bit: error <= scale/2', np.abs(Wq * s - W).max() <= s / 2 + 1e-7)
check('2-bit uses only {-1,0,1}', set(np.unique(quantise_tensor(W, 2)[0]).tolist()) <= {-1, 0, 1})
check('round-half-up (floor(v+0.5)): +0.5 -> 1, -0.5 -> 0', list(quantise_tensor(np.array([[0.5, -0.5, 1.0]]), 2)[0][0]) == [1, 0, 1])
Wz, sz = quantise_tensor(np.zeros((2, 3), np.float32), 8)
check('all-zero tensor does not divide by zero', (Wz == 0).all() and sz > 0)

# ---- TODO 2
params = [(rng.normal(0, .2, (16, 12)).astype(np.float32), rng.normal(0, .1, 16).astype(np.float32)),
          (rng.normal(0, .2, (8, 16)).astype(np.float32), rng.normal(0, .1, 8).astype(np.float32)),
          (rng.normal(0, .2, (6, 8)).astype(np.float32), rng.normal(0, .1, 6).astype(np.float32))]
Xc = rng.normal(0, 1, (50, 12)).astype(np.float32)
am = calibrate(params, Xc)
h0 = np.maximum(Xc @ params[0][0].T + params[0][1], 0); h1 = np.maximum(h0 @ params[1][0].T + params[1][1], 0)
check('calibrate returns 3 values', len(am) == 3)
check('calibrate values = max|input|, max h0, max h1', np.allclose(am, [np.abs(Xc).max(), h0.max(), h1.max()]))
L = quantise(params, am, 8)
check('quantise: Wq int8, bq int32', all(l['Wq'].dtype == np.int8 and l['bq'].dtype == np.int32 for l in L))
check('in_scale = act_max / 127', all(np.isclose(l['in_scale'], a / 127) for l, a in zip(L, am)))
check('bias in accumulator units', all(np.abs(l['bq'] * l['in_scale'] * l['w_scale'] - b).max() <= l['in_scale'] * l['w_scale'] / 2 + 1e-6
                                         for l, (_, b) in zip(L, params)))

# ---- TODO 3
Xq = quantise_input(Xc, L[0]['in_scale'])
s = int_forward(L, Xq)
check('int_forward output shape/dtype (N,6) float32', s.shape == (50, 6) and s.dtype == np.float32)
fl = Xc
for i, (Wf, bf) in enumerate(params):
    fl = fl @ Wf.T + bf
    if i < 2: fl = np.maximum(fl, 0)
check('int8 argmax agrees with float on >= 90% (random net)', (s.argmax(1) == fl.argmax(1)).mean() >= 0.9)
check('int8 scores close to float (max err < 5% of range)', np.abs(s - fl).max() < 0.05 * (fl.max() - fl.min()))
# overflow guard: all-127 inputs x all-127 weights over 600 inputs must not wrap at int8/int16
big = [dict(Wq=np.full((1, 600), 127, np.int8), w_scale=1.0, in_scale=1.0, bq=np.zeros(1, np.int32))]
check('no int8/int16 overflow in accumulator (127*127*600)', np.isclose(int_forward(big, np.full((1, 600), 127, np.int8))[0, 0], 127 * 127 * 600, rtol=1e-6))
# determinism
check('deterministic', np.array_equal(int_forward(L, Xq), int_forward(L, Xq)))

bad = [n for n, ok in checks if not ok]
print(f'\n{len(checks) - len(bad)}/{len(checks)} checks passed'); sys.exit(1 if bad else 0)
