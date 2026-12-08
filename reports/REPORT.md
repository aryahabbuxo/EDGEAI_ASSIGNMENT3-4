# Assignments 3 & 4: The Doorbell That Reads Your Hand
**Team 5 "Edgy":** Kanishk Pundir, Anushka Phookan, Kasireddy Venkata Bhavanish Reddy, Arya Habbu

> **How to use this file.** It is the master skeleton for the PDF. Each section says who owns it. Owners: paste your text under your heading, keep the heading. Kanishk assembles the PDF at the end (target Sat 12 Dec). Use the **notebook's** question numbers (Q1 to Q13), not the numbering inside other files. Every figure needs a caption that states the **finding**, not just the title. Every number comes from the notebook or a `results_*.json`, not typed by hand.

---

## 1. The four required plots (+ extras)

### Figure 1: Gestures (Kanishk)
![Gestures](figures/gestures.png)
 Shake and knock are both high-energy, but a shake is a long run of 5 to 6 swings per second with gyro above 200 deg/s, while a knock is 2 to 4 short spikes; tilt is the only gesture where gravity changes direction (about 109 degrees).

![Three windows per gesture](figures/gestures_3_per_class.png)
 Three different windows of each gesture: size, timing and orientation are random, so a gesture is a family of shapes, not one curve.

### Figure 2: PTQ vs QAT (Anushka)
![PTQ vs QAT](figures/ptq_vs_qat.png)
 Rounding after training (PTQ) works fine down to 4 bits but fails at 2 bits (38.3%); training with rounding (QAT) brings 2 bits back up to 77.5%.

### Figure 3: Placement (Bhavanish)
TODO(Bhavanish): insert `figures/placement.png` and a one-line finding caption.

### Figure 4: Verdict (Anushka)
TODO(Anushka): insert `figures/verdict.png` and a one-line finding caption.

### Extra: float confusion matrix (Kanishk)
![Float confusion matrix](figures/confusion_float.png)
 The float model is perfect on idle, circle and tilt; its 12 errors are concentrated on shake (14/20) and knock (15/20).

TODO: add confusion matrices for ptq2 and qat2 (cell B in `kanishk/kanishk_cells.py`, after the team's final run).

---

## 2. Tables from tasks 6 to 9 (build from `results_*.json`, never by hand)

### Task 6: board vs our Python (Bhavanish)
TODO(Bhavanish): per model, how many of 120 answers match `int_forward` with kernel `c`, and the largest score difference.

### Task 7: placement, warm and cold, two runs per model (Bhavanish)
TODO(Bhavanish): table with min, max and run-to-run difference.

### Task 8: kernels c, ansi, simd (Kanishk)
TODO(Kanishk): paste output of cell C (`kanishk/kanishk_cells.py`) once the four results files are in the repo.

| model | c (us) | ansi (us) | simd (us) | simd / c speed-up | ansi vs c | simd agrees with c | ansi agrees with c |
|---|---|---|---|---|---|---|---|
| ptq8 | | | | | | /120 | /120 |
| ptq2 | | | | | | /120 | /120 |
| qat2 | | | | | | /120 | /120 |

### Task 9: verdict table (Anushka)
TODO(Anushka): size (stored and packed), accuracy, best time and where, agreement with Python.

---

## 3. Predicted vs measured

### Task 4: PTQ (Arya)
Source: `team5_predictions.md`. TODO(Arya): one predicted-vs-measured table with the reason where we were wrong.

### Task 7 (Bhavanish)
TODO(Bhavanish): predictions were written before the board runs.

### Task 8 (Kanishk)
Predictions are in `report/TASK8_PREDICTIONS.md` (committed before any board result existed; the git commit time is the proof).
TODO(Kanishk): table of predicted vs measured, and why we were wrong where we were.

---

## 4. Answers to Q1 to Q13

### Q1 (Kanishk): the gestures
Describe each gesture, knock vs shake, tilt vs the rest, why accel is never zero when idle.

- **idle:** nothing happens. The three accelerometer lines are flat, at about x = -0.3 g, y = 0.55 g, z = 0.7 g in the plotted window, and the gyro only wobbles within about +/-7 deg/s. Across all idle windows, peak motion is only 0.08 g and about 5 deg/s.
- **wave:** a smooth side-to-side sine, about 2 swings in the window. The gyro swings up to about 100 deg/s (98 deg/s typical) and accel reaches about 0.57 g.
- **circle:** two accelerometer axes (x and y) move as sines that are shifted against each other, about one cycle per second. It is gentle: accel about 0.47 g and gyro only about 32 deg/s, much smaller than a wave.
- **shake:** fast and large. The plot shows about 9 to 10 swings in under 2 s (roughly 5 to 6 per second), accel reaching about 2 to 3 g and gyro up to 200 to 400 deg/s. It is the only gesture whose average accel magnitude is above 1 g (1.32 g, against 1.00 to 1.06 for the others).
- **knock:** flat, then 2 to 4 very short spikes. The plotted window has two, at about 0.6 s and 0.85 s. Each reaches about 1 g or more in accel z (about 2.5 g typical) and dies out in under 0.2 s. The gyro only spikes briefly (about 50 deg/s in the plot).
- **tilt:** no repeating wave. The accel lines move slowly and cross over: in the plot z falls from 1.0 g to about 0.45 g while x rises to 0.9 g, and the gyro makes one smooth hump (about 85 deg/s on one axis). The direction of gravity turns by about 109 degrees (median), while every other gesture changes it by 3 degrees or less (median).

**Knock vs shake.** Both can reach 2 g or more, but a shake is a long run of repeated cycles (about 5 to 6 per second) that fills most of the window, with large gyro swings of 200+ deg/s. A knock is just 2 to 4 short bursts with quiet gaps, and much less gyro (about 100 deg/s).

**Tilt vs everything else.** It is the only gesture where the baseline moves. Gravity's direction rotates (about 109 degrees), the change is slow and one-way, and there is no oscillation.

**Why accel is never zero when idle.** Gravity always pulls on the sensor with 1 g (about 8192 counts). Which axes show it depends on how the sensor sits in the hand (the magnitude is still about 1.00 g). Sensor bias and noise add a little more.

### Task 2 baseline (Kanishk)
The float model (600 -> 64 -> 32 -> 6) has 40,742 parameters, which is 162,968 bytes as float32. On the 120 held-out windows it gets 108 correct (0.900). One window is 0.83 points, so a difference of one or two windows is noise.

Idle (20/20), circle (20/20) and tilt (20/20) are perfect, and wave is 19/20 (one wave called circle). The weak classes are shake (14/20) and knock (15/20). Shake windows were called circle 4 times and knock 2 times. Knock windows were called idle 4 times and circle once. The wrongly classified windows had lower peak acceleration than the correct ones (median peak 1.36 g for wrong shakes vs 1.66 g for right ones; 1.60 g for wrong knocks vs 2.40 g for right ones), which suggests a weak shake looks like a gentler gesture and a weak knock looks like idle. This rests on only 5 to 6 wrong windows per class, so it is a hint, not proof.

### Q2, Q3 (Arya)
Source: `team5_report_answers_arya.md`.

### Q4, Q5 (Anushka)
**Q4. Where did PTQ break, and why?**

PTQ kept 90% accuracy at 8, 6 and 4 bits. At 3 bits it dropped a little, to 85%. At 2 bits it fell to 38.3% (46 of 120).

With 2 bits, a weight can only be -1, 0 or +1 (times a step size). The step size is set by the biggest weight in the layer, so any weight smaller than about half of the biggest one becomes 0. That turned 99% of the weights in layer 0 into 0, and 91% and 84% in layers 1 and 2.

We also tried making one layer 2-bit at a time and keeping the others at 8 bits. Only layer 0: 91 of 120 right. Only layer 1: 98. Only layer 2: 84. All three: 46. So no single layer causes the drop; the damage adds up across all three. The model also never learned to deal with this, because the rounding was done after training.

**Q5. Why does QAT recover most of it? What does `x + (q - x).detach()` do?**

In QAT the model trains a bit more (15 epochs) with the rounding already switched on. It sees the rounded weights it will really have, so it adjusts to them. At 2 bits this raised accuracy from 38.3% to 77.5% (93 of 120). It is still lower than the float model, and each weight can still only be -1, 0 or +1.

`x` is the original number and `q` is the rounded one.
- When the model makes a prediction, `x + q - x` is just `q`, so it uses the rounded number.
- When the model learns, `detach()` treats `(q - x)` as a fixed number, so the learning signal goes straight to `x` as if there were no rounding.

This is called the straight-through estimator. We need it because rounding is like a staircase: flat almost everywhere, so on its own it gives no learning signal.

At 8, 6 and 4 bits, QAT scored 92.5%, a bit above the float model's 90%. This is not because rounding helps: when we trained the float model for the same 15 extra epochs without rounding, it also got 92.5%. So at 2 bits the fair comparison is 77.5% against about 92.5%.

### Q6 (Bhavanish)
TODO

### Q7, Q8 (Bhavanish)
TODO

### Q9, Q10, Q11 (Kanishk)
TODO(Kanishk): after the board results. Skeleton answers are in `kanishk/kanishk_task8_notes.md`.

### Q12, Q13 (Anushka)
**Q12. Why is a 2-bit model no smaller as built, and how would we pack it?**

Right now each weight gets a full byte, even though a 2-bit weight only needs 2 bits. So ptq2 takes 41,048 bytes on the board, the same as ptq8 (`model_bytes` in INFO). qat2 is stored the same way. That is 40,640 bytes of weights plus 408 bytes of int32 biases.

Since one byte has 8 bits, we could fit four 2-bit weights in each byte. Then the weights would take 40,640 / 4 = 10,160 bytes, about 10,568 with the biases: roughly a quarter of the size.

However, before using each weight, the board would have to pull its 2 bits out of the byte (a shift and a mask) and turn them back into -1, 0 or +1. That is extra work every time. We did not build or time a packed version, so we don't know how much slower it would be.

**Q13.** TODO: needs the qat2 board results.

---

## 5. The four TODO functions, explained in our own words
Source: `team5_todo_explanations.md` (Arya, TODO 1 to 3). Each member must be able to explain one function aloud without notes.

### TODO 4: `fake_quant(x, maxabs, bits)` (Anushka)
**What it is for:** in QAT the model keeps training, but we want it to "feel" the rounding the board will do. `fake_quant` rounds a number onto the small grid of allowed values, but gives it back as a normal decimal number so training can continue.

```python
qmax = 2 ** (bits - 1) - 1
```
How many steps we have on each side of zero. 8 bits gives 127 steps, 2 bits gives only 1 (so the values are just -1, 0, +1).

```python
scale = maxabs / qmax if maxabs > 0 else 1.0
```
How big one step is. We pick it so the biggest number fits exactly on the last step. If all numbers are zero, we use 1.0 so we never divide by zero.

```python
q = torch.clamp(torch.floor(x / scale + 0.5), -qmax, qmax) * scale
```
Snap each number to its nearest step:
1. `x / scale`: count how many steps the number is.
2. `floor(... + 0.5)`: round to the nearest whole step (halves go up, the same as the board).
3. `clamp(...)`: make sure it stays between -qmax and +qmax.
4. `* scale`: turn the steps back into a normal number.

Example at 2 bits with `maxabs = 1`: 0.7 becomes 1, 0.3 becomes 0, -0.8 becomes -1.

```python
return x + (q - x).detach()
```
A trick that does two jobs:
- **When the model makes a prediction:** `x + q - x` is just `q`, so it uses the rounded number.
- **When the model learns:** `detach()` tells PyTorch to treat `(q - x)` as a fixed number, so the learning signal goes straight to `x` as if no rounding happened.

This is called the **straight-through estimator**. We need it because rounding is like a staircase: flat almost everywhere, so on its own it gives no learning signal and the weights would never change.

It is used inside the model during QAT, on the weights (at `bits`) and on the values passed between layers (always 8 bits).

**Check:** `team5_test_fake_quant.py` passes 18/18. It shows `fake_quant` rounds exactly like `quantise_tensor` at 8, 6, 4, 3 and 2 bits, and that the learning signal passes through unchanged.

## 6. What broke and how we fixed it
See `WHAT_BROKE.md` (one row per problem, with the error text).


