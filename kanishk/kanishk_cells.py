# =====================================================================================
# Kanishk's extra notebook cells (Team 5). Paste each block into doorbell_gesture.ipynb.
# Nothing here changes the models, so board results stay valid.
# =====================================================================================

# ---------- CELL A: paste right after the Task 2 cell (needs P, Xt, yt, float_forward, FLOAT_ACC) ----------
def confusion(scores, labels, n=6):
    C = np.zeros((n, n), int)
    for t_, p_ in zip(labels, scores.argmax(1)): C[t_, p_] += 1
    return C            # rows = true gesture, columns = predicted gesture

def show_confusion(C, title, fname=None):
    per_class = C.diagonal() / C.sum(1)
    print(f'{title}: overall {C.diagonal().sum() / C.sum():.3f}  (1 window = {100 / C.sum():.2f} points)')
    print('per-class accuracy:', {g: f'{a:.2f} ({d}/{s})' for g, a, d, s in zip(GESTURES, per_class, C.diagonal(), C.sum(1))})
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(C, cmap='Blues')
    for i in range(6):
        for j in range(6): ax.text(j, i, C[i, j], ha='center', va='center', color='white' if C[i, j] > C.max() / 2 else 'black')
    ax.set_xticks(range(6), GESTURES, rotation=45); ax.set_yticks(range(6), GESTURES)
    ax.set_xlabel('predicted'); ax.set_ylabel('true'); ax.set_title(title)
    plt.tight_layout()
    if fname: plt.savefig(fname, dpi=150)
    plt.show()

C_float = confusion(float_forward(P, Xt), yt)
show_confusion(C_float, f'Team {TEAM}: float model', 'confusion_float.png')
print(f'{N_PARAMS:,} parameters = {N_PARAMS * 4:,} bytes as float32;  float accuracy {FLOAT_ACC:.3f} = {round(FLOAT_ACC * 120)}/120')

# ---------- CELL B: paste at the very end (after Task 9) for the extra per-class confusion matrices ----------
# (float, ptq2, qat2: shows which gestures break and which recover; uses the board-matching int_forward)
for name, sc in [('ptq2', laptop['ptq2']), ('qat2', laptop['qat2'])]:
    show_confusion(confusion(sc, yt), f'Team {TEAM}: {name}', f'confusion_{name}.png')

# ---------- CELL C: paste after Task 8 cell. Table + evidence for Q9 and Q10 ----------
def warm(r, k):  # warm time of kernel k, SRAM if it fit, else flash (same rule as the notebook)
    return bench(r, 'sram', k, 0) or bench(r, 'flash', k, 0)

print(f"{'model':5s} {'c us':>8s} {'ansi us':>8s} {'simd us':>8s} | {'ansi/c':>6s} {'c/ansi':>6s} {'simd/ansi':>9s} {'c/simd':>6s} | agree ansi simd | board-vs-laptop (c)")
for n, r in R.items():
    if r['info']['model_type'] != 'int8': continue
    t_ = {k: warm(r, k) for k in KERNELS}
    ans = {k: np.array(r['answers'][k]) for k in KERNELS}
    lap = laptop[n].argmax(1)
    print(f"{n:5s} {t_['c']:8.1f} {t_['ansi']:8.1f} {t_['simd']:8.1f} | {t_['ansi']/t_['c']:6.2f} {t_['c']/t_['ansi']:6.2f} {t_['ansi']/t_['simd']:9.2f} {t_['c']/t_['simd']:6.2f} | "
          f"{(ans['ansi']==ans['c']).sum():4d}/120 {(ans['simd']==ans['c']).sum():3d}/120 | {(ans['c']==lap).sum()}/120")
    # Q10 evidence: are the windows where ESP-NN disagrees the ones with a small margin between best and 2nd-best score?
    S = np.array(r['scores']); top2 = np.sort(S, axis=1)[:, -2:]; margin = top2[:, 1] - top2[:, 0]
    dis = (ans['simd'] != ans['c']) | (ans['ansi'] != ans['c'])
    if dis.any():
        print(f"      {dis.sum()} windows disagree; their score margin (kernel c) median {np.median(margin[dis]):.3f} "
              f"vs all windows median {np.median(margin):.3f}  -> small margin = a +-1 step can flip the answer")
    # largest board-vs-laptop score difference (Task 6 requirement); scores in results are rounded to 5 decimals
    print(f"      largest |board score - laptop score| (kernel c): {np.abs(S - laptop[n]).max():.5f}")
