"""Kanishk (Team 5): Task 8 analysis, read-only.

Reads the FINAL board result files (results_*.json, runs/results_*_run{1,2}.json) and the four model_*.npz.
It does NOT run the team notebook and changes nothing, so the board results stay valid.

Run from the repo root:   python kanishk/task8_analysis.py
Needs: numpy, matplotlib (team_motion.py is in the repo root).
Writes: reports/figures/confusion_float_ptq2_qat2.png  and prints the tables used in reports/REPORT.md.
"""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.getcwd())
from team_motion import GESTURES, test_list

TEAM = 5
NAMES = ["float", "ptq8", "ptq2", "qat2"]
INT8 = ["ptq8", "ptq2", "qat2"]
KERNELS = ["c", "ansi", "simd"]
yt = np.array([GESTURES.index(g) for _, g in test_list(TEAM)])
R = {n: json.load(open(f"results_{n}.json")) for n in NAMES}
RUNS = {n: [json.load(open(f"runs/results_{n}_run{k}.json")) for k in (1, 2)] for n in NAMES}
assert all(r["team"] == TEAM for r in R.values()), "results are not for team 5"


def us(r, place, kernel, cold=0):
    for b in r["bench"]:
        if (b["place"], b["kernel"], b["cold"]) == (place, kernel, cold):
            return b["avg_us"]
    raise KeyError((place, kernel, cold))


def ans(n, k):
    return np.array(R[n]["answers"][k])


# ---------------------------------------------------------------- Table 1: SRAM, warm (the Task 8 table)
print("### Table 1. Warm time per inference with the weights in SRAM (us), and agreement with kernel c\n")
print("| model | c (us) | ansi (us) | simd (us) | ansi vs c | simd vs c | ansi agrees with c | simd agrees with c | accuracy c / ansi / simd |")
print("|---|---|---|---|---|---|---|---|---|")
for n in INT8:
    c, a, s = (us(R[n], "sram", k) for k in KERNELS)
    agree = {k: int((ans(n, k) == ans(n, "c")).sum()) for k in KERNELS}
    acc = " / ".join(f"{(ans(n, k) == yt).mean():.3f}" for k in KERNELS)
    print(f"| {n} | {c:.1f} | {a:.1f} | {s:.1f} | {c/a:.2f}x faster | {c/s:.2f}x faster | {agree['ansi']}/120 | {agree['simd']}/120 | {acc} |")
print(f"| float | {us(R['float'],'sram','c'):.1f} | not available | not available | - | - | - | - | {(ans('float','c')==yt).mean():.3f} (c only) |")

# ---------------------------------------------------------------- Table 2: speed-up by placement
print("\n### Table 2. Speed-up by where the weights live (ptq8, warm; ptq2 and qat2 are within 0.1 %)\n")
print("| placement | c (us) | ansi (us) | simd (us) | c to ansi | ansi to simd | c to simd |")
print("|---|---|---|---|---|---|---|")
for p in ("sram", "psram", "flash"):
    c, a, s = (us(R["ptq8"], p, k) for k in KERNELS)
    print(f"| {p} | {c:.1f} | {a:.1f} | {s:.1f} | {c/a:.2f}x | {a/s:.2f}x | {c/s:.2f}x |")
worst = max(abs(us(R[n], p, k) - us(R["ptq8"], p, k)) / us(R["ptq8"], p, k) for n in ("ptq2", "qat2") for p in ("sram", "psram", "flash") for k in KERNELS)
print(f"\nLargest difference between the three int8 models in any cell: {100*worst:.2f} %")

# ---------------------------------------------------------------- Table 3: run-to-run spread (all warm averages)
spread = max(abs(us(RUNS[n][0], p, k) - us(RUNS[n][1], p, k)) for n in INT8 for p in ("sram", "psram", "flash") for k in KERNELS)
rel = max(abs(us(RUNS[n][0], p, k) - us(RUNS[n][1], p, k)) / us(RUNS[n][1], p, k) for n in INT8 for p in ("sram", "psram", "flash") for k in KERNELS)
print(f"\n### Run-to-run spread\nOver all int8 models, placements and kernels (warm averages), run 1 and run 2 differ by at most {spread:.2f} us ({100*rel:.2f} %).")

# ---------------------------------------------------------------- Table 4: float vs int8 c
print("\n### Table 3. float vs int8 with the plain loop (kernel c, warm, us)\n")
print("| placement | float | ptq8 c | ptq8 simd |")
print("|---|---|---|---|")
for p in ("sram", "psram", "flash"):
    print(f"| {p} | {us(R['float'],p,'c'):.1f} | {us(R['ptq8'],p,'c'):.1f} | {us(R['ptq8'],p,'simd'):.1f} |")
macs = 600 * 64 + 64 * 32 + 32 * 6
print(f"\nMultiply-adds per inference: {macs:,}. At 240 MHz, ptq8 kernel c in SRAM is about "
      f"{us(R['ptq8'],'sram','c')*240/macs:.1f} cycles per multiply-add and simd about {us(R['ptq8'],'sram','simd')*240/macs:.1f} "
      f"(upper bounds: they include the input conversion and the last layer).")

# ---------------------------------------------------------------- Table 5: why do they disagree?  (scores are kernel c scores)
print("\n### Table 4. Disagreements with ESP-NN and the score margin (kernel c scores)\n")
print("One integer step in the last layer's input changes a score by in_scale x w_scale (the 'step').\n")
print("| model | step | median margin (top1 - top2) | windows disagreeing | of those: margin = 0 (tie) | margin = exactly 1 step | any other margin | ties among agreeing windows |")
print("|---|---|---|---|---|---|---|---|")
for n in INT8:
    q = np.load(f"model_{n}.npz")
    step = float(q["in_scale2"]) * float(q["w_scale2"])
    S = np.array(R[n]["scores"]); srt = np.sort(S, axis=1); m = srt[:, -1] - srt[:, -2]
    dis = ans(n, "simd") != ans(n, "c")
    assert (ans(n, "ansi") == ans(n, "simd")).all(), "ansi and simd should agree"
    t0 = m < 1e-4; t1 = np.abs(m - step) < 1e-3
    print(f"| {n} | {step:.5f} | {np.median(m):.3f} | {int(dis.sum())} | {int((dis & t0).sum())} | {int((dis & t1).sum())} | {int((dis & ~t0 & ~t1).sum())} | {int((~dis & t0).sum())} |")
print("\nansi and simd gave identical answers on all 120 windows for every int8 model.")

# ---------------------------------------------------------------- Figure: confusion matrices from the BOARD answers (kernel c)
def conf(pred):
    C = np.zeros((6, 6), int)
    for t, p in zip(yt, pred): C[t, p] += 1
    return C

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
print("\n### Per-class accuracy from the board answers (kernel c, 20 windows per gesture)\n")
print("| model | " + " | ".join(GESTURES) + " | overall |"); print("|---|" + "---|" * 7)
for ax, n in zip(axes, ["float", "ptq2", "qat2"]):
    C = conf(ans(n, "c")); ax.imshow(C, cmap="Blues", vmin=0, vmax=20)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, C[i, j], ha="center", va="center", color="white" if C[i, j] > 10 else "black", fontsize=9)
    ax.set_xticks(range(6), GESTURES, rotation=45); ax.set_yticks(range(6), GESTURES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{n}: {C.diagonal().sum()}/120 ({C.diagonal().sum()/120:.3f})")
    print(f"| {n} | " + " | ".join(f"{d}/20" for d in C.diagonal()) + f" | {C.diagonal().sum()}/120 |")
plt.suptitle("Team 5: answers given by the board (kernel c), 120 held-out windows", y=1.0)
plt.tight_layout(); os.makedirs("reports/figures", exist_ok=True)
plt.savefig("reports/figures/confusion_float_ptq2_qat2.png", dpi=140, bbox_inches="tight")
print("\nwrote reports/figures/confusion_float_ptq2_qat2.png")
