"""Team 5 (Edgy) - Assignments 3 & 4 - Arya's part: Tasks 3-4 end to end, headless.
Runs the notebook up to Task 4, then writes:
  model_float.npz, model_ptq8.npz, model_ptq2.npz   (the QAT model comes from Anushka's Task 5)
  team5_ptq_results.json                              (PTQ table + per-layer weight stats)
  team5_ptq_vs_bits.png                               (PTQ accuracy vs weight bits)
Usage: python team5_arya_ptq_report.py
"""
import json, os, sys
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, '.')
nb = json.load(open('doorbell_gesture.ipynb'))
g = {'__name__': 'notebook'}
for i, c in enumerate(nb['cells'][:19]):
    if c['cell_type'] == 'code':
        exec(''.join(c['source']), g)
np, plt = g['np'], g['plt']
P, ACT_MAX, BITS, PTQ, FLOAT_ACC, Xt, yt, MU, SD = (g[k] for k in ('P', 'ACT_MAX', 'BITS', 'PTQ', 'FLOAT_ACC', 'Xt', 'yt', 'MU', 'SD'))
quantise, int_forward, quantise_input, float_forward = (g[k] for k in ('quantise', 'int_forward', 'quantise_input', 'float_forward'))

def save_float(path, params, name):
    d = dict(kind='float', name=name, mu=MU, sd=SD)
    for i, (W, b) in enumerate(params): d[f'W{i}'], d[f'b{i}'] = W, b
    np.savez(path, **d)
def save_int(path, layers, bits, name):
    d = dict(kind='int8', name=name, bits=bits, mu=MU, sd=SD)
    for i, L in enumerate(layers):
        for k, v in L.items(): d[f'{k}{i}'] = v
    np.savez(path, **d)
save_float('model_float.npz', P, 'float')
save_int('model_ptq8.npz', quantise(P, ACT_MAX, 8), 8, 'ptq8')
save_int('model_ptq2.npz', quantise(P, ACT_MAX, 2), 2, 'ptq2')

flo = float_forward(P, Xt).argmax(1)
res = dict(team=g['TEAM'], float_acc=FLOAT_ACC, n_test=len(yt), one_window_pct=100 / len(yt), act_max=ACT_MAX, ptq={})
for b in BITS:
    L = quantise(P, ACT_MAX, b)
    s = int_forward(L, quantise_input(Xt, L[0]['in_scale']))
    res['ptq'][b] = dict(acc=PTQ[b], windows_correct=int(round(PTQ[b] * len(yt))), same_as_float=float((s.argmax(1) == flo).mean()),
                         distinct_weight_values=[int(np.unique(l['Wq']).size) for l in L],
                         zero_fraction=[float((l['Wq'] == 0).mean()) for l in L])
json.dump(res, open('team5_ptq_results.json', 'w'), indent=1)

plt.figure(figsize=(6, 3.5))
plt.plot(BITS, [PTQ[b] for b in BITS], 'o-', label='PTQ'); plt.axhline(FLOAT_ACC, ls='--', c='gray', label='float')
plt.gca().invert_xaxis(); plt.xlabel('weight bits'); plt.ylabel('accuracy, 120 held-out windows'); plt.legend(); plt.grid(alpha=.3)
plt.title('Team 5: PTQ accuracy vs weight bits'); plt.tight_layout(); plt.savefig('team5_ptq_vs_bits.png', dpi=150)
print(f"{'bits':>4} {'acc':>6} {'windows':>8} {'agree w/ float':>15} {'0-fraction L0/L1/L2':>24}")
for b in BITS:
    r = res['ptq'][b]; print(f"{b:4d} {r['acc']:6.3f} {r['windows_correct']:5d}/120 {r['same_as_float']:14.1%}   " + ' / '.join(f'{z:.2f}' for z in r['zero_fraction']))
