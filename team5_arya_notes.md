# Team 5 (Edgy) · Assignments 3 & 4 · Arya's notes (Tasks 3–4, TODOs 1–3)

Use these to LEARN the code, then write your own explanation in the PDF. Faculty will ask any of us about any step.

## Results (team_motion data for Team 5, seed = 5)
| weight bits | PTQ acc | windows /120 | same answer as float | zero weights L0 / L1 / L2 |
|---|---|---|---|---|
| float | 0.900 | 108 | - | - |
| 8 | 0.900 | 108 | 100.0% | 0.02 / 0.01 / 0.01 |
| 6 | 0.900 | 108 | 99.2% | 0.08 / 0.05 / 0.02 |
| 4 | 0.900 | 108 | 95.8% | 0.35 / 0.21 / 0.10 |
| 3 | 0.850 | 102 | 85.0% | 0.70 / 0.44 / 0.25 |
| 2 | 0.383 | 46 | 39.2% | 0.99 / 0.91 / 0.84 |
Float model: 40,742 params = 162,968 B. One test window = 0.83 percentage points. Activation ranges entering each layer: 9.45, 27.71, 48.01.

## The three TODOs in one line each
- TODO 1 `quantise_tensor`: scale = max|W| / qmax (qmax = 2^(bits-1) - 1); Wq = clip(floor(W/scale + 0.5), -qmax, qmax) as int8. Zero point is 0.
- TODO 2a `calibrate`: run the FLOAT model on 300 train windows; record max|input|, then max after ReLU of layer 0 and of layer 1 -> the range of what ENTERS each layer.
- TODO 2b `quantise`: per layer: Wq/w_scale from TODO 1; in_scale = act_max[i]/127 (activations always 8-bit); bq = round(b / (in_scale*w_scale)) as int32.
- TODO 3 `int_forward`: acc = Xq(int32) @ Wq(int32).T + bq (int32); hidden: a = clip(floor(acc*M + 0.5), 0, 127), M = in_scale*w_scale/next_in_scale in float32; last: scores = acc * (in_scale*w_scale).

## Why each design choice (draft answers, rewrite in your own words)
- Q2 scale / zero point: scale = how much real value one integer step is; zero point = which integer means real 0. Zero point 0 works for weights because they are roughly symmetric around 0. After ReLU activations are all >= 0, so with zero point 0 the negative half of int8 (-127..-1) is never used -> half the range wasted; an asymmetric zero point would fix that.
- Q3 bias is int32 in units of in_scale*w_scale: each product w_q*a_q is worth in_scale*w_scale real units, so the accumulator counts in those units; the bias must be in the same units to be added. int32 because 600 products of up to 127*127 reach ~9.7M, far beyond int8/int16,.
- Cast to int32 BEFORE multiplying: int8*int8 in NumPy stays int8 and silently wraps.
- Q4 where PTQ broke: 2-bit has only {-1,0,+1}; 99% of layer-0 weights became 0, so the first layer almost forgets its input (acc ~ just the bias). 3-bit still has 7 levels and loses a little; 4-bit and up are within one rounding step per weight and keep the same answers.
- Why the board can match NumPy exactly with kernel `c`: integer accumulation is exact (no rounding order issues), and the one float step is a single float32 multiply + floor, which is deterministic and the same in NumPy float32.

## Prediction to write BEFORE you look at the run (commit it to the PDF with a timestamp)
(Our measured values above were produced after the notebook was finished; if you want an honest prediction, write yours now before reading the table, e.g. "8/6 bit identical to float, 4 bit within 1-2 windows, 3 bit drops several windows, 2 bit collapses toward chance (1/6 = 16.7%)".)

## Bugs hit while building / how to avoid them
- `import team_motion` fails in nbconvert/Colab unless run from the folder with `PYTHONPATH=.`
- Do not change anything before Task 6 without re-exporting all four models.
