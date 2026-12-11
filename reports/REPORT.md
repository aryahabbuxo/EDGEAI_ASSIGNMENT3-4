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
![Placement](figures/placement.png)
 Kernel c, mean of two runs per model (whiskers min..max run, too small to see: < 0.2 µs). The 41 KB int8 models are larger than the 32 KB data cache, so cold ≈ warm everywhere and flash/PSRAM are slower than SRAM even warm; the 163 KB float model makes this 2.9× worse from flash. SRAM is always fastest, PSRAM always beats flash.

### Figure 4: Verdict (Anushka)
![Verdict](figures/verdict.png)
 ptq8 is as accurate as float (0.900) at a quarter of the size and 3.5 times the speed. The 2-bit models would be four times smaller again if packed, but they are less accurate (qat2 0.775, ptq2 0.383) and no faster. Accuracy is with kernel `c`, and times are the fastest warm run.

### Extra: float confusion matrix (Kanishk)
![Float confusion matrix](figures/confusion_float.png)
 The float model is perfect on idle, circle and tilt; its 12 errors are concentrated on shake (14/20) and knock (15/20).

### Extra: where the 2-bit models break (Kanishk)
![Confusion matrices: float, ptq2, qat2](figures/confusion_float_ptq2_qat2.png)
ptq2 collapses on wave (0/20) and tilt (1/20), and qat2 wins most of it back, but shake (10/20) and wave (12/20) stay weak. Built from the board's own answers with kernel c (`kanishk/task8_analysis.py`); the board matches our Python on 120/120 windows for every model, so these are the same answers as `int_forward`.

| model | idle | wave | circle | shake | knock | tilt | overall |
|---|---|---|---|---|---|---|---|
| float | 20/20 | 19/20 | 20/20 | 14/20 | 15/20 | 20/20 | 108/120 |
| ptq2 | 14/20 | 0/20 | 6/20 | 10/20 | 15/20 | 1/20 | 46/120 |
| qat2 | 20/20 | 12/20 | 15/20 | 10/20 | 18/20 | 18/20 | 93/120 |

In ptq2, 11 waves are called circle, 6 wave windows are called tilt, and 18 of the 20 tilts are called wave. QAT fixes idle (20/20), knock (18/20) and tilt (18/20) but 7 shakes are still called wave. The float model's own errors were mostly shake and knock.

---

## 2. Tables from tasks 6 to 9 (build from `results_*.json`, never by hand)

### Task 6: board vs our Python (Bhavanish)
| model | laptop acc | kernel | board acc | same answer as laptop | largest score difference |
|---|---|---|---|---|---|
| float | 0.900 | c | 0.900 | 120/120 | 0.00002 |
| ptq8 | 0.900 | c | 0.900 | 120/120 | 0.00000 |
| ptq8 | 0.900 | ansi | 0.900 | 120/120 |  |
| ptq8 | 0.900 | simd | 0.900 | 120/120 |  |
| ptq2 | 0.383 | c | 0.383 | 120/120 | 0.00000 |
| ptq2 | 0.383 | ansi | 0.350 | 105/120 |  |
| ptq2 | 0.383 | simd | 0.350 | 105/120 |  |
| qat2 | 0.775 | c | 0.775 | 120/120 | 0.00000 |
| qat2 | 0.775 | ansi | 0.800 | 110/120 |  |
| qat2 | 0.775 | simd | 0.800 | 110/120 |  |

Scores in `results_*.json` are rounded to 5 decimals, so a difference up to 0.00001 means 'identical'.
Float's 0.00002 is a real, tiny float rounding difference (see Q6); it changes none of the 120 answers.

### Task 7: placement, warm and cold, two runs per model (Bhavanish)
#### Memory on the board (from INFO, latest run)

| model | weights + biases (bytes) | SRAM free | largest SRAM block | PSRAM free | placements that failed |
|---|---|---|---|---|---|
| float | 162,968 | 328,184 | 270,324 | 8,115,756 | none |
| ptq8 | 41,048 | 334,280 | 278,516 | 8,115,756 | none |
| ptq2 | 41,048 | 334,280 | 278,516 | 8,115,756 | none |
| qat2 | 41,048 | 334,280 | 278,516 | 8,115,756 | none |

#### Time per inference, kernel c (microseconds)

Each cell: average over the runs, then [min .. max of the run averages] and the spread (max - min) / mean. Warm = 200 inferences, cold = 100 with the cache emptied before each.

| model | place | warm avg | warm runs | warm spread | cold avg | cold runs | cold spread | cold / warm | runs |
|---|---|---|---|---|---|---|---|---|---|
| float | flash | 6465.3 | 6465.3 .. 6465.3 | 0.0% | 6465.1 | 6465.1 .. 6465.1 | 0.0% | 1.00x | 2 |
| float | sram | 2241.7 | 2241.7 .. 2241.7 | 0.0% | 2243.7 | 2243.7 .. 2243.7 | 0.0% | 1.00x | 2 |
| float | psram | 3971.0 | 3970.9 .. 3971.0 | 0.0% | 3971.5 | 3971.5 .. 3971.5 | 0.0% | 1.00x | 2 |
| ptq8 | flash | 3889.2 | 3889.2 .. 3889.2 | 0.0% | 3893.2 | 3893.1 .. 3893.3 | 0.0% | 1.00x | 2 |
| ptq8 | sram | 3268.2 | 3268.2 .. 3268.2 | 0.0% | 3271.0 | 3271.0 .. 3271.1 | 0.0% | 1.00x | 2 |
| ptq8 | psram | 3712.6 | 3712.6 .. 3712.6 | 0.0% | 3713.7 | 3713.7 .. 3713.7 | 0.0% | 1.00x | 2 |
| ptq2 | flash | 3888.0 | 3887.9 .. 3888.0 | 0.0% | 3892.1 | 3892.0 .. 3892.1 | 0.0% | 1.00x | 2 |
| ptq2 | sram | 3266.9 | 3266.9 .. 3267.0 | 0.0% | 3269.9 | 3269.9 .. 3269.9 | 0.0% | 1.00x | 2 |
| ptq2 | psram | 3711.4 | 3711.4 .. 3711.4 | 0.0% | 3712.5 | 3712.4 .. 3712.5 | 0.0% | 1.00x | 2 |
| qat2 | flash | 3888.1 | 3888.1 .. 3888.2 | 0.0% | 3892.0 | 3892.0 .. 3892.1 | 0.0% | 1.00x | 2 |
| qat2 | sram | 3267.0 | 3267.0 .. 3267.1 | 0.0% | 3270.2 | 3270.2 .. 3270.2 | 0.0% | 1.00x | 2 |
| qat2 | psram | 3711.5 | 3711.5 .. 3711.6 | 0.0% | 3712.5 | 3712.5 .. 3712.6 | 0.0% | 1.00x | 2 |

#### Jitter inside one run (latest run, kernel c): min and max single inference (us)

| model | place | warm min | warm max | cold min | cold max |
|---|---|---|---|---|---|
| float | flash | 6462 | 6468 | 6462 | 6469 |
| float | sram | 2240 | 2245 | 2242 | 2248 |
| float | psram | 3967 | 3972 | 3967 | 3973 |
| ptq8 | flash | 3885 | 3891 | 3889 | 3895 |
| ptq8 | sram | 3266 | 3272 | 3269 | 3275 |
| ptq8 | psram | 3709 | 3715 | 3710 | 3716 |
| ptq2 | flash | 3883 | 3890 | 3888 | 3893 |
| ptq2 | sram | 3265 | 3271 | 3268 | 3274 |
| ptq2 | psram | 3707 | 3714 | 3709 | 3715 |
| qat2 | flash | 3883 | 3890 | 3887 | 3893 |
| qat2 | sram | 3265 | 3271 | 3268 | 3274 |
| qat2 | psram | 3708 | 3714 | 3709 | 3715 |

### Task 8: kernels c, ansi, simd (Kanishk)
All numbers come from the final `results_*.json` (run 2; run 1 is in `runs/`) with `python kanishk/task8_analysis.py`. Warm, weights in SRAM, microseconds per inference. Output is saved in `kanishk/task8_output.md`.

| model | c (us) | ansi (us) | simd (us) | ansi vs c | simd vs c | ansi agrees with c | simd agrees with c | accuracy c / ansi / simd |
|---|---|---|---|---|---|---|---|---|
| ptq8 | 3268.2 | 2244.8 | 638.5 | 1.46x faster | 5.12x faster | 120/120 | 120/120 | 0.900 / 0.900 / 0.900 |
| ptq2 | 3267.0 | 2244.9 | 638.5 | 1.46x faster | 5.12x faster | 105/120 | 105/120 | 0.383 / 0.350 / 0.350 |
| qat2 | 3267.1 | 2244.8 | 638.5 | 1.46x faster | 5.12x faster | 110/120 | 110/120 | 0.775 / 0.800 / 0.800 |
| float | 2241.7 | not available | not available | - | - | - | - | 0.900 (c only) |

The three int8 models are within 0.04 % of each other in every cell, and run 1 and run 2 differ by at most 0.14 us (0.01 %). ansi and simd gave identical answers on all 120 windows for every model. One window is 0.83 points, so the accuracy changes under ESP-NN (ptq2 -4 windows, qat2 +3 windows) are noise, not a better or worse kernel.

**Speed-up depends on where the weights live** (ptq8, warm):

| placement | c (us) | ansi (us) | simd (us) | c to ansi | ansi to simd | c to simd |
|---|---|---|---|---|---|---|
| sram | 3268.2 | 2244.8 | 638.5 | 1.46x | 3.52x | 5.12x |
| psram | 3712.6 | 2687.0 | 1270.7 | 1.38x | 2.11x | 2.92x |
| flash | 3889.2 | 2868.4 | 2086.6 | 1.36x | 1.37x | 1.86x |

**float vs int8 with the plain loop** (kernel c, warm, us):

| placement | float | ptq8 c | ptq8 simd |
|---|---|---|---|
| sram | 2241.7 | 3268.2 | 638.5 |
| psram | 3971.0 | 3712.6 | 1270.7 |
| flash | 6465.3 | 3889.2 | 2086.6 |

**Why ESP-NN disagrees with c** (scores are the board's kernel c scores; one integer step in the last layer's input moves a score by in_scale x w_scale, the "step"):

| model | step | median margin (top1 - top2) | windows disagreeing | of those: margin = 0 (tie) | margin = exactly 1 step | any other margin | ties among agreeing windows |
|---|---|---|---|---|---|---|---|
| ptq8 | 0.00186 | 6.048 | 0 | 0 | 0 | 0 | 0 |
| ptq2 | 0.23638 | 0.473 | 15 | 8 | 7 | 0 | 12 |
| qat2 | 0.26346 | 0.263 | 10 | 4 | 6 | 0 | 13 |

### Task 9: verdict table (Anushka)
| Model | Stored size | Size if packed | Accuracy (kernel c) | Fastest time (where) | Accuracy at that speed | Board = Python (kernel c) |
|---|---|---|---|---|---|---|
| float | 162,968 B | 162,968 B | 0.900 (108/120) | 2,242 µs (SRAM, c) | 0.900 | 120/120 |
| ptq8 | 41,048 B | 41,048 B | 0.900 (108/120) | 639 µs (SRAM, simd) | 0.900 | 120/120 |
| ptq2 | 41,048 B | 10,568 B | 0.383 (46/120) | 639 µs (SRAM, simd) | 0.350 | 120/120 |
| qat2 | 41,048 B | 10,568 B | 0.775 (93/120) | 639 µs (SRAM, simd) | 0.800 | 120/120 |

Sizes and times are from `results_<model>.json` (two board runs each). "Size if packed" puts four 2-bit weights in each byte (10,160 B) and keeps the 102 biases as int32 (408 B); it was calculated, not built. The fastest time is the best warm average. The `simd` kernel changes a few ptq2 and qat2 answers (105/120 and 110/120 agree with `c`), so accuracy is shown for both kernels.

---

## 3. Predicted vs measured

### Task 4: PTQ (Arya)
Source: `team5_predictions.md`. The Task 4 predictions were written after the sweep had run (see LLM log), so they are reasoning, not a blind guess; the QAT prediction was written before QAT ran.

| bits | predicted | measured | where we were wrong, and why |
|---|---|---|---|
| 8 | 0.900 | 0.900 | — |
| 6 | 0.900 | 0.900 | — |
| 4 | 0.850 | 0.900 | The weights that become zero are the small ones; zeroing only them (float weights kept) still gives 108/120. |
| 3 | 0.700 | 0.850 | Same reason: zeroing only those weights gives 104/120. |
| 2 | 0.400 | 0.383 | — |
| 2 (QAT) | 0.550 | 0.775 | Underestimated: QAT let the useful weights settle on values that survive at ±1 × scale. |

### Task 7 (Bhavanish)
Source: `bhavanish/TASK7_PREDICTIONS.md` (drafted on 7 Dec, before any board run, but first committed on 8 Dec in the same commit as our first board results (731c569), so git does not prove the order. The file has not been edited since; the wrong predictions are left exactly as written) and `bhavanish/tables_task6_7.md`. ESP32-S3 data cache in our build: 32 KB, 8-way, 32-byte line size (`~/.arduino15/packages/esp32/tools/esp32s3-libs/3.3.12/sdkconfig`, esp32 core 3.3.12).

| quantity | prediction | reason | measured | right? why not? |
|---|---|---|---|---|
| int8 models fit in SRAM | yes | 41 KB is far below the ~300 KB of free internal heap we expect | yes (41,048 B vs 278,516 B largest block; `sram_free` 334,280 B) | Right. |
| float model fits in SRAM | probably yes, but it depends on the largest free block | 163 KB needs one block that big; the free heap is split up | yes (162,968 B vs 270,324 B largest block; `sram_free` 328,184 B) | Right — ~107 KB to spare. |
| int8, warm: flash vs sram vs psram | all within a few % | 41 KB fits in a 64 KB cache, so after the first run every weight is a cache hit wherever it lives | flash 3889.2 µs, psram 3712.6 µs, sram 3268.2 µs (ptq8; flash 19% slower) | Wrong — our core's data cache is 32 KB (1,024 lines), smaller than 41,048 B (1,283 lines), so warm runs miss the cache. |
| int8, cold, sram | about the same as warm sram | SRAM is not behind the cache, so emptying the cache changes nothing for the weights | ptq8 3271.0 vs 3268.2 µs; ptq2 3269.9 vs 3266.9 µs; qat2 3270.2 vs 3267.0 µs (1.00x) | Right — SRAM is not behind the cache. |
| int8, cold, flash and psram | clearly slower than warm, maybe 1.5x to 3x | every weight cache line must be fetched again over the external bus | ptq8: flash 3893.2 vs 3889.2 µs, psram 3713.7 vs 3712.6 µs (1.00x; +0.1%) | Wrong — because 41 KB > 32 KB cache, warm already missed every line, so evicting adds only 1–4 µs. |
| cold psram vs cold flash | psram faster | on the N16R8 the PSRAM is octal (8 data lines), the flash is quad (4 lines) | ptq8 3713.7 vs 3893.2 µs; float 3971.5 vs 6465.1 µs | Right — octal PSRAM refills faster than quad flash. |
| float, warm, flash/psram vs sram | flash and psram slower even warm | 163 KB is bigger than the cache, so even warm runs keep missing | flash 6465.3 µs (2.88x), psram 3971.0 µs (1.77x) vs sram 2241.7 µs | Right — 162,968 B is ~5× the 32 KB cache. |
| float vs int8, any place | float several times slower | 4x the bytes, float maths instead of int8 | flash 6465.3 vs 3889.2 µs (1.66x); psram 3971.0 vs 3712.6 µs (1.07x); sram 2241.7 vs 3268.2 µs (0.69x) | Wrong in SRAM — the S3 has a hardware float32 FPU, while kernel `c` int8 sign-extends byte by byte; int8 only wins with SIMD (638.6 µs in SRAM). |
| ptq2 vs ptq8 time | the same | same bytes, same loop: the value of a weight does not change the work | flash warm 3888.0 vs 3889.2 µs; sram warm 3266.9 vs 3268.2 µs; psram warm 3711.4 vs 3712.6 µs | Right — 2-bit weights are stored 1 per byte (same 41,048 B and loop). |
| run-to-run spread, warm | below 2% | same code, same data, nothing else running | 0.0% across all models and places (<= 0.09 µs diff) | Right — deterministic single-task execution. |
| run-to-run spread, cold | larger than warm | depends on bus timing and what the eviction left in the cache | 0.0% across all models and places (max diff 0.21 µs, ptq8 flash cold) | Overestimated — cold runs were just as steady as warm (< 0.01%). |
| inside one run: max much higher than min | yes, a few outliers | interrupts (USB, the RTOS tick) land inside some inferences | span 5–7 µs (0.15–0.22%), e.g. qat2 flash warm 3883..3890 µs, float sram warm 2240..2245 µs | Smaller than expected — only ~0.2% jitter because nothing else runs on the core. |

### Task 8 (Kanishk)
The predictions are in `reports/TASK8_PREDICTIONS.md`. It was committed on 3 Dec 14:18 (`git log`), five days before the first board result (8 Dec 15:31), so the order is: predict, then measure. They were drafted with Claude (see the LLM log) and left unchanged afterwards.

| # | prediction | measured | verdict | why |
|---|---|---|---|---|
| 1 | ansi is about as fast as c (0.8x to 1.3x) | ansi is 1.46x faster than c in SRAM (1.38x PSRAM, 1.36x flash) | **wrong** | Both are plain multiply-add loops, so we expected the same speed. ESP-NN's portable C is clearly faster. We did not find out why: we did not compare compiler settings or the generated assembly. |
| 2 | simd is 3x to 6x faster than c | 5.12x in SRAM (inside the range), 2.92x in PSRAM and 1.86x in flash (below it) | **right only for SRAM** | We treated it as a compute question. With weights in flash or PSRAM the chip waits for memory, so the fast maths cannot show. |
| 3 | 2-bit models run at the same speed as 8-bit | within 0.04 % in every cell | **right** | Same bytes and same loop: a 2-bit weight still takes one byte. |
| 4 | simd disagrees with c on a few windows out of 120 | ptq8 0, ptq2 15, qat2 10 | **partly wrong** | "A few" fits ptq8 but not the 2-bit models: 10 to 15 windows is 8 to 12.5 % of the test set. |
| 5 | the 2-bit models disagree more than ptq8 | yes: 15 and 10 against 0 | **right** | Explained with the score step in Q10: for 2-bit one step moves a score by 0.24 to 0.26, for ptq8 by 0.002. |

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
**Q2. What are a scale and a zero point? Why can we use zero point 0 here, and where would a non-zero zero point help?**

Scale tells us how much real value one integer step represents. For example, if the scale is 0.05, one integer step represents 0.05 in the original value. The zero point is the integer that represents real value 0.0, using the formula real value = scale × (integer − zero point). Zero point 0 works for weights because weights can be both positive and negative and are generally distributed around zero, so real zero naturally maps to integer zero. After ReLU, every activation is greater than or equal to zero, meaning the negative integer values from -127 to -1 are never used and half of the signed int8 range is wasted. A non-zero zero point could shift the range so real zero maps to -128 and the maximum maps to +127. This uses all 255 levels (-128 to +127) instead of only 128 (0 to 127), giving about twice the precision for non-negative activations. However, the kit still uses zero point 0 because it keeps calculations simple and avoids an extra subtraction in every multiplication on the board.

**Q3. Why is the bias int32, in units of in_scale × w_scale?**

One integer input multiplied by one integer weight represents a real value measured in units of in_scale × w_scale. The accumulator counts its values in these same units, which are called acc_scale. The bias must be converted into the same units before addition because we can only correctly add two numbers measured in the same unit, just like metres and centimetres must be converted before addition. Our acc_scale is approximately 0.00019, so a bias of 0.1 becomes approximately 533 integer units, far beyond int8's maximum of 127. Also, the accumulated sum can reach 127 × 127 × 600 ≈ 9.7 million, so int32 is needed to prevent overflow. The accumulator is already int32 on the board, as shown by int32_t acc = B[o]; in mlp.h, so the bias simply initializes the accumulator without requiring an additional data type conversion.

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
**With kernel `c`, does the board give exactly the same answers as our `int_forward`? Why is that possible?**

**Measured.** Yes. With kernel `c` the board agreed with our Python on **120/120** windows for float, ptq8, ptq2 and qat2. The largest difference between a board score and a laptop score was **0.00000** for ptq8, ptq2 and qat2 (identical to all 5 saved decimals) and **0.00002** for float. Board accuracy equals laptop accuracy: float 0.900, ptq8 0.900, ptq2 0.383, qat2 0.775.

**Why integers can match exactly.** Nearly all the work is int8 × int8 products added into an int32 accumulator. Integer addition is exact, and the order does not matter: (a + b) + c equals a + (b + c), and 600 products of at most 127 × 127 stay near 10 million, far inside int32. So the ESP32's one-by-one loop and NumPy's matrix product reach the same integer.

Only three steps use floats, and each is one float32 operation written the same way on both sides: quantising the input (`floor(x / in_scale + 0.5)`), the requantise between layers (`floor(acc * M + 0.5)`, with M stored as the same float32 by `export_model.py` and by our notebook), and the final `acc * out_scale`. IEEE-754 float32 gives the same result for the same single operation on any machine, so both round to the same integers, and the final scores match to every digit we saved.

**Why float models usually do not match to the last bit.** A float sum of 600 terms is rounded after every addition, and float addition is not associative, so the result depends on the order. NumPy's BLAS adds in blocks with vector instructions; the board adds one term at a time. Our float model shows exactly this: scores differ in the 5th decimal (0.00002), but not enough to change any of the 120 answers.

**Contrast with ESP-NN (from the same runs).** For ptq8, `ansi` and `simd` also agree with `c` on 120/120. For ptq2 they agree on only **105/120** and accuracy drops from 0.383 to 0.350. ESP-NN requantises with an integer multiplier and a shift instead of our one float multiply, so a value can land one step away; a 2-bit model has tiny score margins, so that one step flips 15 answers. (Kanishk explains this in Q10.) For qat2, `ansi` and `simd` agree with `c` on **110/120** windows (ptq2: 105/120, ptq8: 120/120). Their accuracy is 0.800 against 0.775 with `c`, but that is 3 windows (2.5 points), within the noise, so ESP-NN is not "better": it rounds some windows differently, and a few of them happen to land right.

### Q7, Q8 (Bhavanish)
**Q7. Why do the warm times hardly depend on where the weights are, while the cold times do?**

**Measured, kernel c, mean of 2 runs (µs per inference):**

| model | bytes | flash warm | flash cold | SRAM warm | SRAM cold | PSRAM warm | PSRAM cold |
|---|---|---|---|---|---|---|---|
| ptq8 | 41,048 | 3889.2 | 3893.2 | 3268.2 | 3271.0 | 3712.6 | 3713.7 |
| ptq2 | 41,048 | 3888.0 | 3892.1 | 3266.9 | 3269.9 | 3711.4 | 3712.5 |
| qat2 | 41,048 | 3888.1 | 3892.0 | 3267.0 | 3270.2 | 3711.5 | 3712.5 |
| float | 162,968 | 6465.3 | 6465.1 | 2241.7 | 2243.7 | 3971.0 | 3971.5 |

**What we found is not what the question expects, and the reason is our cache size.**

- The data cache of our build is **32 KB, 8-way set-associative, with 32-byte lines**: 1,024 lines in total. Source: the esp32 Arduino core 3.3.12 build configuration, `~/.arduino15/packages/esp32/tools/esp32s3-libs/3.3.12/sdkconfig` (`CONFIG_ESP32S3_DATA_CACHE_32KB=y`, `CONFIG_ESP32S3_DATA_CACHE_8WAYS=y`, `CONFIG_ESP32S3_DATA_CACHE_LINE_32B=y`). The chip could run a 64 KB data cache; the Arduino core chooses 32 KB and gives the other 32 KB to the heap. Flash and PSRAM are read through this cache; internal SRAM is read directly.
- Our int8 model is **41,048 bytes = 1,283 cache lines**, which is *more* than the 1,024 lines the cache holds. One inference walks through all the weights in order, so by the time it comes back to the first weights (next inference) they have already been pushed out by the later ones. **Every inference misses the cache, even a "warm" one.** So:
  - cold ≈ warm everywhere: emptying the cache first adds at most 4 µs (about 0.1%), because there was almost nothing useful left in it anyway;
  - warm flash (3889 µs) and warm PSRAM (3713 µs) are **slower than warm SRAM (3268 µs)**: about 621 µs and 444 µs per inference are spent fetching weights over the external bus.
- With a 64 KB cache the 41 KB model would fit, warm flash would equal warm SRAM, and only cold runs would pay. That is the behaviour the question describes; it holds for models smaller than the cache. (Rebuilding the core with `CONFIG_ESP32S3_DATA_CACHE_64KB` would be the experiment that proves it; we did not do it.)
- The float model (162,968 bytes, about 5× the 32 KB cache) shows the effect at full size: warm and cold are identical (6465.3 vs 6465.1 µs from flash), and flash is **2.9× slower** than SRAM.
- **PSRAM is faster than flash** in every case (float: 3971 vs 6465 µs). On the N16R8 board the PSRAM is octal (8 data lines) and the flash is quad (4 lines), so a cache line refills faster.
- SRAM: cold equals warm (3271 vs 3268 µs) because SRAM is not behind the cache at all.

**Run-to-run spread.** Run 1 and run 2 (board reset in between) differed by **at most 0.2 µs** in any average (under 0.01%). Inside one run, single inferences ranged over about **7 µs** (e.g. qat2 flash warm: min 3883, max 3890), about 0.2%. So any difference above about 1% is a real effect, and everything in the table above is well beyond the noise. The timing is this steady because nothing else runs on the chip: no Wi-Fi, one task, and USB only between runs.

**Prediction vs measured** (`bhavanish/TASK7_PREDICTIONS.md`, drafted on 7 Dec before any board run, committed together with the first results on 8 Dec (731c569) and never edited since): we predicted warm times to be within a few % across places and cold runs to be 1.5 to 3× slower in flash and PSRAM. **Both were wrong for the int8 models**, because we assumed 41 KB fits in the cache. We were right that PSRAM beats flash when cold, that SRAM is unaffected by emptying the cache, that ptq2 takes the same time as ptq8, and that the float model is slower from flash and PSRAM even when warm.

**Bonus finding (for Q9 / Q13).** Float in SRAM (2242 µs) is *faster* than int8 with our plain loop in SRAM (3268 µs). The S3 has a hardware floating-point unit with a fused multiply-add, while the int8 loop has to load each byte, sign-extend it, multiply and add. Int8 only wins with ESP-NN's vector instructions: `simd` in SRAM takes **639 µs** (3.5× faster than float in SRAM). And `simd` from flash takes 2087 µs: fast maths is wasted if the weights have to come over the external bus. (Likely explanation; it could be confirmed from the compiled assembly.)

**Q8. Which models fit in SRAM, and how much SRAM was free? Where would a 2 MB model live?**

**Measured (INFO).**

| model on board | sram_free (bytes) | sram_largest (bytes) | weights + biases needed | fits in SRAM? |
|---|---|---|---|---|
| ptq8 / ptq2 | 334,280 | 278,516 | 41,048 | yes |
| float | 328,184 | 270,324 | 162,968 | yes |
| qat2 | 334,280 | 278,516 | 41,048 | yes |

PSRAM: 8,388,608 bytes, 8,115,756 free; largest block 7,995,380. No `PLACE` failed in any run.

- What decides it is the **largest free block**, not the total: the copy needs one piece of memory in a row (plus up to 16 bytes of alignment padding per array). Float needs 162,968 bytes and the largest block was 270,324, so it fits with about 107 KB to spare.
- `sram_free` is lower with the float model (328,184 vs 334,280: 6,096 bytes less) because its two activation buffers are float32 (8,192 bytes) instead of int8 (2,048 bytes). And our RX-buffer fix took 3,976 bytes (338,256 with the original sketch and the demo model, 334,280 after).

**A 2 MB model.** The S3 has 512 KB of internal SRAM in total and only about 270 KB in one free block on our board, so 2 MB can never be placed in SRAM. It would have to live in **flash** (16 MB, already there after upload, no copy needed) or **PSRAM** (8 MB, copied at boot).

Cost, estimated from our own float measurements: the extra time over SRAM was 4,224 µs for 162,968 bytes from flash (about **39 MB/s**) and 1,729 µs from PSRAM (about **94 MB/s**). 2 MB is about 64× a 32 KB cache, so every inference would stream all of it:

- from flash: 2,097,152 B / 39 MB/s ≈ **54 ms** per inference, just for moving the weights;
- from PSRAM: 2,097,152 B / 94 MB/s ≈ **22 ms** per inference.

That is a bandwidth limit, not a compute limit, and it would cost energy (external reads draw more power than SRAM). A gesture model only needs one answer per 2 s window, so 22 to 54 ms would still work for a doorbell, but it would be 10 to 25× slower than our float model in SRAM (2.2 ms), and 35 to 85× slower than ptq8 with simd in SRAM (0.64 ms). Ways out: pack the weights (2-bit, 4 per byte: 2 MB of int8 becomes 512 KB), keep the most-used layer in SRAM, or use a smaller model.

### Q9, Q10, Q11 (Kanishk)

**Q9. How much faster is simd than c, and where does the gain come from? What is SIMD?**

With the weights in SRAM (warm), ptq8 takes 3,268 us with our plain loop (c), 2,245 us with ESP-NN's portable C (ansi) and 639 us with ESP-NN's S3 vector version (simd). So simd is **5.12x faster than c** (c divided by simd). ptq2 and qat2 give the same ratio, and our two runs agree to 0.14 us.

We predicted that ansi would be about as fast as c, so that the whole gain would be the vector instructions. That was only partly right. ansi is already 1.46x faster than c (we do not know why), and simd is a further 3.52x faster than ansi (1.46 x 3.52 = 5.12). So the vector instructions are the bigger part of the gain, but not all of it.

SIMD means "single instruction, multiple data": one instruction works on a whole register of values at once, instead of one value at a time. The ESP32-S3 datasheet lists a 128-bit data bus and dedicated SIMD instructions (ESP32-S3 Series Datasheet v2.1, "CPU and Memory" features, https://documentation.espressif.com/esp32-s3_datasheet_en.html). 128 bits is 16 int8 values, so in principle up to 16 multiply-adds per instruction; we did not read the Technical Reference Manual for the exact register layout. We measured only 3.52x over ansi. We did not measure why; a likely reason is that the input conversion and the last layer still run as normal code and that the vector loads have to wait for memory.

The gain also depends on where the weights live. simd over c is 5.12x in SRAM, 2.92x in PSRAM and only 1.86x in flash. From flash, simd takes 2,087 us, which is 3.3x slower than from SRAM, while the plain loop is only 1.19x slower from flash (3,889 against 3,268 us). Once the maths is fast, the chip spends its time waiting for the weights, and the 41 KB model does not fit in the 32 KB data cache (Bhavanish found this in the core's sdkconfig), so each pass reads from the real memory. Fast maths only pays off when the weights are in SRAM.

One more finding: with the plain loop, float in SRAM (2,242 us) is faster than int8 (3,268 us), so int8 does not save time by itself. It saves bytes: from flash, float takes 6,465 us against 3,889 us for int8. int8 only wins on speed with simd. (We have not tested why float is faster in SRAM. A possible reason is that the S3 has a single-precision floating-point unit, which the same datasheet lists.)

**Q10. Why does ESP-NN disagree with our loop on some windows, and why more for the 2-bit models?**

Our loop does one float multiply and one rounding with `floor(x + 0.5)`, the same rule as our Python. ESP-NN turns the multiplier into an integer multiplier and a shift and rounds in two steps. So for some hidden activations the two can differ by one integer step. ansi and simd gave identical answers on all 120 windows for every model, so the difference is ESP-NN's rounding against ours, not vector against scalar.

Agreement with c: ptq8 120/120, ptq2 105/120, qat2 110/120. The reason only the 2-bit models disagree is how much one step is worth. In the last layer, one integer step moves a score by in_scale x w_scale. For ptq8 that is 0.0019. For ptq2 it is 0.236 and for qat2 it is 0.263, because with only the values -1, 0, +1 the weight scale is large. The median gap between the best and second-best score is 6.05 for ptq8, more than 3,000 steps, so a one-step difference can never change its answer. For the 2-bit models the median gap is 0.47 and 0.26, about two steps or one.

The data fit this exactly. All 25 windows where ESP-NN disagreed (15 for ptq2, 10 for qat2) had a gap of exactly 0 (a tie: 12 windows) or exactly one step (13 windows). None had any other gap. A one-step change in a hidden activation decides those windows. Ties are common in the 2-bit models: 20 of 120 windows for ptq2 and 17 of 120 for qat2, and ptq8 has none. We only have the board's c scores, not ESP-NN's, so we cannot show directly that an activation moved by one step; the evidence is consistent with it, not a proof.

The accuracy changes under ESP-NN are noise: ptq2 goes from 0.383 to 0.350 (4 windows fewer) and qat2 from 0.775 to 0.800 (3 windows more). One goes down and the other up, so ESP-NN is not a better or worse kernel, it just flips a few coin-flip windows.

**Q11. Why can the float model not use ESP-NN?**

ESP-NN's layer kernels work only on int8: an int8 input, int8 weights and an int32 bias (the `s8` in `esp_nn_fully_connected_s8_...`). The float model has float32 weights, so there is nothing for them to run. The float model's INFO line lists only kernel `c`, `results_float.json` has only kernel c entries, and so the float row in our table says "not available". That is a limit of the library, not a bug.

### Q12, Q13 (Anushka)
**Q12. Why is a 2-bit model no smaller as built, and how would we pack it?**

Right now each weight gets a full byte, even though a 2-bit weight only needs 2 bits. So ptq2 takes 41,048 bytes on the board, the same as ptq8 (`model_bytes` in INFO). qat2 is stored the same way. That is 40,640 bytes of weights plus 408 bytes of int32 biases.

Since one byte has 8 bits, we could fit four 2-bit weights in each byte. Then the weights would take 40,640 / 4 = 10,160 bytes, about 10,568 with the biases: roughly a quarter of the size.

However, before using each weight, the board would have to pull its 2 bits out of the byte (a shift and a mask) and turn them back into -1, 0 or +1. That is extra work every time. We did not build or time a packed version, so we don't know how much slower it would be.

**Q13. Which version would you ship, with which placement and kernel, and why?**

We would ship **ptq8, with the weights in SRAM and the `simd` kernel.**

- It is as accurate as the float model: both get 108 of 120 right.
- It is 3.5 times faster: 639 µs, against 2,242 µs for float.
- It is about four times smaller: 41,048 bytes, against 162,968.
- The fast `simd` kernel gives the same answers as the plain one on all 120 windows, so the speed costs no accuracy.

The 2-bit models are worse. ptq2 gets only 46 of 120 right, and qat2 gets 93. As built, both are the same size and speed as ptq8. Packing them would make them smaller, but we did not build or time that.

---

## 5. The four TODO functions, explained in our own words
Source: `team5_todo_explanations.md` (Arya, TODO 1 to 3).

### TODO 1 to 3 (Arya)
#### TODO 1: `quantise_tensor(W, bits)`

**(1) What is qmax, and what is it for 8 bits and 2 bits?**
qmax is the maximum positive integer that can represent a quantised weight.

Formula: qmax = 2^(bits - 1) - 1

8 bits: qmax = 127, range = -127 to +127.

2 bits: qmax = 1, range = -1 to +1.


**(2) Why do we take the largest absolute weight?**
We take the largest absolute weight to calculate a scale that can accommodate every weight without exceeding the allowed quantisation range.


**(3) What does scale mean in plain words?**
Scale tells us how much real-world weight value one integer step represents. For example, if scale = 0.05, one integer step represents 0.05 in the original weight.


**(4) Why the if maxabs > 0 else 1.0? What would break without it?**
If all weights are zero, maxabs is zero and scale would become zero. Dividing by zero would cause errors or invalid values. Using 1.0 prevents division by zero.


**(5) What does W / scale do?**
It converts the original floating-point weights into values measured in integer steps so they can be rounded.


**(6) Why floor(v + 0.5) instead of Python's round()?**
Python's round() uses round-to-even for exact halfway values, whereas floor(v + 0.5) rounds halfway values towards positive infinity. This matches the board's rounding behaviour.


**(7) Why clip to ±qmax?**
Clipping ensures that no quantised weight exceeds the allowed integer range, preventing overflow and keeping values representable.


**(8) Why int8, even for 2-bit weights?**
The computer and board store the quantised values in int8 containers for convenient processing. Even when only three values are used, they can still be stored as int8.


**(9) How do you get the original weight back, roughly?**
Multiply the quantised integer weight by its scale.

W_reconstructed = Wq × scale


#### TODO 2a: `calibrate(params, Xcal)`

**(1) Why do activations need calibrating when weights don't?**
Weights are fixed after training, but activations change depending on the input data. Calibration measures the range of values flowing between layers so they can be represented accurately using integers.


**(2) Why is the first value abs().max(), but later ones just max()?**
The input can contain both positive and negative values, so we need the largest absolute value. Later layers use ReLU, which removes negative values, so their activations are non-negative and only the maximum is needed.


**(3) Why loop over params[:-1] and skip the last layer?**
The last layer produces the final output scores rather than activations passed into another layer. Therefore, we only need calibration values for inputs to each layer, not another hidden activation after the final layer.


**(4) Why use the float model, and why 300 training windows rather than test windows?**
The float model provides accurate reference activations without quantisation errors. We use training windows for calibration so the test data remains unseen and can be used for fair evaluation.


**(5) What do your three numbers (9.45, 27.71, 48.01) mean?**
They represent the maximum activation magnitudes measured at three stages of the network:

9.45: maximum absolute input activation.

27.71: maximum activation after the first hidden layer.

48.01: maximum activation after the second hidden layer.

These values help determine the scaling factors used to convert activations into integers.


#### TODO 2b: `quantise(params, act_max, bits)`

**(1) Why is in_scale always divided by 127, whatever bits is?**
Activations are always quantised to 8 bits (int8, maximum magnitude 127), whatever the weight bit width. Only the weights change bits, so in_scale always divides by 127.


**(2) What is acc_scale?**
acc_scale represents how much real value one integer step in the accumulated result represents.

acc_scale = in_scale × w_scale

An integer input multiplied by an integer weight represents the product of their two scales in real-number terms.


**(3) Why must the bias be divided by acc_scale before it is added?**
The matrix multiplication produces an integer accumulator measured in units of acc_scale. The bias must be converted into the same integer units before addition so both values represent the same scale.


**(4) Why int32 for the bias, and not int8?**
The bias can become much larger after scaling, and it is added to the accumulated products of many weights. Int32 provides a much larger range and prevents overflow.

For example, acc_scale is tiny: layer 0 is:

0.07438 × 0.00252 ≈ 0.00019

So a bias of just 0.1 becomes approximately 534 integer units, far beyond int8's maximum of 127.


#### TODO 3: `int_forward(layers, Xq)`

**(1) Why cast to int32 before multiplying? What goes wrong otherwise?**
Int8 multiplication and accumulation can overflow because int8 has a very limited range.

For example:

127 × 127 × 600 = 9,677,400

This is much larger than the maximum int8 value of 127.

The sneaky part: NumPy does not raise an error. Int8 × int8 stays int8 and silently wraps around, giving wrong answers with no warning. Int32 provides enough range to safely accumulate these products.


**(2) What is acc in real-number terms?**
acc is the integer sum of all input-activation and weight products, plus the quantised bias. Its real-world value is approximately:

real_acc = acc × in_scale × w_scale


**(3) What does M do? Why divide by the next layer's in_scale?**
M converts the current integer accumulator into the integer scale required by the next layer.

M = (current in_scale × current w_scale) / (next in_scale)

Dividing by the next layer's input scale ensures the output integers are represented in the correct units for the next layer.


**(4) Why compute M in float32 specifically?**
The board implementation in mlp.h uses float32 arithmetic. Using float32 in Python ensures that our Python gives bit-for-bit the same answers as the board's kernel C. Task 6 checks this.


**(5) How does clip(y, 0, 127) do the ReLU at the same time?**
ReLU changes all negative values to zero. Clipping to the range 0 to 127 does exactly that while also ensuring the result fits the positive activation range stored in int8.


**(6) Why isn't the last layer requantised? What does it return instead?**
The last layer produces the final class scores (logits). These scores are converted back into approximate floating-point values using the accumulator scale.

output = acc × in_scale × w_scale

This allows the model to compare its final class scores without introducing another unnecessary quantisation step.


**(7) How did you prove this function is correct?**
We compared the integer forward-pass results against the original float model in the TODO 3 check cell. The experiment showed that int8 inference matched float inference on all 120 test windows (120/120).

Also, 28 unit tests (team5_test_quantiser.py) check ranges, bias units, overflow and determinism. All 28 tests pass.

Part B: Understanding the experimental results

Experimental results:

Bits	Accuracy	Zero weights in layer 0

8	0.900	2%

6	0.900	8%

4	0.900	35%

3	0.850	70%

2	0.383	99%


**(7) Which of your guesses were right, and which were wrong?**
My guesses for 8-bit, 6-bit and 2-bit quantisation were approximately correct. My 4-bit guess was wrong because accuracy stayed at 0.900 instead of dropping to 0.850. My 3-bit guess was also too pessimistic because accuracy was 0.850.


**(8) Something that surprised you: why did 4 bits not drop at all, even though 35% of layer-0 weights became zero?**
The large-magnitude weights survived quantisation. They dominate the sum in each neuron, so losing smaller weights barely changes which gesture wins. Therefore, the model maintained its original accuracy.


**(9) Why did 2 bits collapse? Use the 99% number in your answer.**
At 2 bits, 99% of layer-0 weights became zero, meaning almost all the weights lost their contribution. The model lost too much information, causing accuracy to collapse to 0.383. However, 0.383 is still above chance (0.17) because the 1% of surviving weights in layer 0 and the less-damaged later layers (91% and 84% zeros) still carry a little signal.


**(10) Why is 3 bits only slightly worse than 4, even though 70% of the weights became zero?**
Although 70% of the weights became zero, the remaining large-magnitude weights preserved much of the useful information. Since these weights dominate the sum in each neuron, losing smaller weights barely changes which gesture wins. This explains why accuracy only decreased slightly to 0.850.


**(11) One thing you learned that you didn't know before running it.**
I learned that the magnitude of a weight matters more than the total number of surviving weights. Large-magnitude weights dominate the sum in each neuron, so many small weights can become zero without changing the predicted gesture.

Part C: Prediction for the next experiment (QAT)


**(12) At 2 bits, will QAT score higher than 0.383? Give a number and a reason.**
My prediction is 0.550. QAT should improve accuracy because the model learns to adjust its weights while accounting for quantisation errors during training.


**(13) Will QAT reach the float model's 0.900 at 2 bits? Why or why not?**
I do not think QAT will reach 0.900 at 2 bits because only three signed values are available for each weight. Although retraining can compensate for some quantisation errors, the extremely limited precision still causes significant information loss.

During development, we tested and debugged the quantiser to ensure that the integer calculations were correct and consistent. We used 28 unit tests covering value ranges, bias units, overflow and determinism. All 28 tests passed.


**In one sentence:**
Our quantiser turns every weight and activation into small integers using scales, allowing the board to run the whole network with integer mathematics while preserving the same predictions as the float model.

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

## 7. LLM log
We used LLMs to learn and to check our work. Each entry says what we asked, what it said, and where it was wrong or had to be checked.

### Bhavanish

| date | tool | what I asked | what it said / gave | where it was wrong or I had to check |
|---|---|---|---|---|
| 7 Dec 2026 | Claude | Read the A3/A4 repo and the project brief; help me plan my part (board check, Task 6, Task 7, Q6 to Q8, video) | A runbook, a script that builds the Task 6/7 tables and placement plot from `results_*.json` (recomputes the laptop answers from the `.npz` files with NumPy only), draft Task 7 predictions, a draft of Q6 to Q8 with blanks for our numbers, a video plan | Said the S3 data cache is "32 or 64 KB depending on configuration" and did not know which the Arduino core uses: I must check (TODO). Its predictions (cold slower in flash/PSRAM, not SRAM; PSRAM faster than flash cold) are to be checked against our runs. Pointed out that `model_qat2.npz` is missing and that re-running the notebook could change the models. |
| 7 Dec 2026 | Claude | Gave it our team plan PDF; asked it to match my files to the plan | Added my dates, my review checklist for Kanishk, a sketch note template, one continuous run in the video, and how to find the data cache size in the Arduino core's sdkconfig | Its first video plan suggested speeding up the middle of a run; our plan wants one continuous run. It could not find the Arduino core's cache size online and told me to read it from my installed sdkconfig. |
| | | | | |
| 8 Dec 2026 | Claude | PING timeout, then the stream failing with `got S 0` | First said move the cable to the USB port (fixed PING); then had me run a debug script, read `frames_ok=0`, and said add `Serial.setRxBufferSize(4096)` | Its first fix was only half: PING worked but streaming still failed. It guessed the RX buffer cause ("fairly sure, not certain"); the fix worked. It predicted warm ≈ cold only if the model fits in a 64 KB cache; our sdkconfig says 32 KB, so its first prediction was wrong |

### Anushka's entries (Task 5, Q4, Q5)

| Date | What I asked | What it said | Where it was wrong or needed checking |
|---|---|---|---|
| 3 Dec 2026 | What each line of `fake_quant` does | Line 1 finds the biggest whole number allowed. Line 2 finds how big one step is. Line 3 snaps the number to the nearest step. The last line makes the model use the rounded number when predicting, but learn as if there were no rounding (the "straight-through estimator"). | We checked it with a test file, and all 18 checks passed. |
| 3 Dec 2026 | Why the model files changed when I ran the notebook again | It guessed tiny rounding differences in the computer's maths. We measured the biggest change: about 0.00005. | This was a guess. We never proved the cause. |
| 3 Dec 2026 | Why QAT scored higher (92.5%) than the float model (90%) at 8, 6 and 4 bits | It said it was probably just the extra 15 rounds of training. | It hadn't tested this. When I asked, we trained the float model 15 more rounds without rounding, and it also got 92.5%. So the guess was right, but only proven after testing. |
| 3 Dec 2026 | Why PTQ fails at 2 bits | It said most weights become 0, so the first layer loses almost all its input. | This went too far. When we made only the first layer 2-bit, the model still got 91 of 120 right. The drop comes from all three layers together. |
| 3 Dec 2026 | How to read the confusion matrix | Each row is the real gesture and each column is the guessed gesture, so the diagonal shows correct answers. | No mistake. The totals matched our results (108, 46 and 93). |


### Arya's entries (Tasks 3–4, TODO 1–3, Q2–Q4)

| Task | What I asked | What it said | Where it was wrong or needed checking |
|---|---|---|---|
| Task 3 (TODO 1–3) | Help me implement the quantiser, calibration and integer forward pass | Gave an implementation and unit tests | I went through each line, wrote the explanations in my own words, and checked it: 28/28 tests pass, int8 matches float on 120/120 windows, and later the board matched it 120/120 with kernel c. |
| Task 4 (PTQ) | Run the PTQ sweep at 8/6/4/3/2 bits | Ran it before I had written my prediction | The README asks to predict first, so my Task 4 prediction is reasoning after the fact (REPORT section 3 says this too). I wrote my QAT prediction (0.550) before QAT was run. |
| Task 4 (Q4) | Why does PTQ collapse at 2 bits? | Said the first layer barely responds because 99% of its weights become 0 | Wrong. Anushka's layer-by-layer test showed that with only layer 0 at 2 bits the model still gets about 90/120. The collapse comes from all three layers together. I fixed Q4. |
| Task 4 (Q4) | Why can small weights be zeroed without losing accuracy? | Said the large weights "dominate the sum" | This was a claim, not a proof. We tested it by zeroing only those weights: 108/120 at 4 bits, 104/120 at 3 bits, so the claim held. |

# Kanishk's entries (Tasks 1, 2, 8, report)

| date | tool | what I asked | what it said / gave | where it was wrong or I had to check |
|---|---|---|---|---|
| 3 Dec | Claude | Which gestures will the float model confuse? | Guessed knock and shake would be confused with each other | **Wrong.** My real confusion matrix shows shake -> circle (4) and knock -> idle (4). I used the matrix, not the guess. |
| 3 Dec | Claude | Check my notebook after Restart and Run All | Said the saved source of the TODO cells still raised NotImplementedError although the outputs showed results, so the file could not be the one that ran, and told me to look for a working Colab copy | Right that the file was inconsistent, but the advice to hunt for my own working copy was a detour: Arya's repo already had TODO 1 to 3 done and Anushka owns TODO 4. I switched to the repo. |
| 12 Dec | Claude | Check that my Task 2 numbers still hold after the team re-ran the notebook and changed the models | Recomputed the confusion matrix from the current `model_float.npz` and the git history: identical (108/120, same matrix); the board's float answers equal the laptop's | Nothing wrong. This check was needed because my Task 2 numbers came from the 3 Dec model. |
| 12 Dec | Claude | Look up the S3 vector and FPU facts for Q9 | Found the Espressif datasheet: 128-bit data bus, dedicated SIMD instructions, single-precision FPU | The datasheet does not give the vector register layout, so the report says "128 bits is 16 int8 values in principle" and says we did not read the TRM. |

---

## 8. Who did what

| Member | What they did |
|---|---|
| Arya Habbu | Set up and owns the GitHub repo. Wrote TODO 1–3 (`quantise_tensor`, `calibrate`, `quantise`, `int_forward`) with help from an LLM (see LLM log), and 28 unit tests for them. Ran the Task 4 PTQ sweep and plot, wrote the predictions log, Q2–Q4 and the line-by-line explanations of TODO 1–3. Reviewed and merged Anushka's QAT branch, wrote the model-check script, and changed the notebook's Task 6 cell to load the saved models so Tasks 6–9 could be run without retraining. |
| Anushka Phookan | Wrote the `fake_quant` function (TODO 4) and tests for it. Trained the 2-bit model with quantisation-aware training (Task 5), made the plot comparing it with plain quantisation (Figure 2), and saved the four model files. Ran three extra checks: confusion matrices, testing each layer at 2 bits on its own, and training the float model for 15 more epochs to show QAT's gain isn't just extra training. Reviewed Arya's quantiser code (TODO 1 to 3). Wrote the TODO 4 explanation, Q4, Q5, Q12, Q13 and the Task 9 table. |
| Kasireddy Venkata Bhavanish Reddy | Ran the day-one board check and fixed two board problems (UART vs USB port; the USB receive buffer losing frames, fixed with `Serial.setRxBufferSize(4096)`). Ran all four models on the board twice each, re-ran them after the models changed on 12 Dec, built the Task 6/7 tables and Figure 3 from the results files, found the 32 KB data cache in the core's sdkconfig, wrote Q6 to Q8, and recorded the video. |
| Kanishk Pundir | Made the Task 1 gesture plots and Q1 and checked the Task 2 float baseline (108/120 and its confusion matrix) against the team's official model. Wrote the Task 8 analysis script (`kanishk/task8_analysis.py`), the Task 8 tables, predicted-vs-measured table, the ptq2/qat2 confusion figure and Q9 to Q11 from the final board results. Assembled the report and the "what broke" log. Drafted Q1, ran the task 2 and task 8, then checked the numbers against the plots and the `results_*.json` files.  |

