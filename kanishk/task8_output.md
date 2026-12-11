### Table 1. Warm time per inference with the weights in SRAM (us), and agreement with kernel c

| model | c (us) | ansi (us) | simd (us) | ansi vs c | simd vs c | ansi agrees with c | simd agrees with c | accuracy c / ansi / simd |
|---|---|---|---|---|---|---|---|---|
| ptq8 | 3268.2 | 2244.8 | 638.5 | 1.46x faster | 5.12x faster | 120/120 | 120/120 | 0.900 / 0.900 / 0.900 |
| ptq2 | 3267.0 | 2244.9 | 638.5 | 1.46x faster | 5.12x faster | 105/120 | 105/120 | 0.383 / 0.350 / 0.350 |
| qat2 | 3267.1 | 2244.8 | 638.5 | 1.46x faster | 5.12x faster | 110/120 | 110/120 | 0.775 / 0.800 / 0.800 |
| float | 2241.7 | not available | not available | - | - | - | - | 0.900 (c only) |

### Table 2. Speed-up by where the weights live (ptq8, warm; ptq2 and qat2 are within 0.1 %)

| placement | c (us) | ansi (us) | simd (us) | c to ansi | ansi to simd | c to simd |
|---|---|---|---|---|---|---|
| sram | 3268.2 | 2244.8 | 638.5 | 1.46x | 3.52x | 5.12x |
| psram | 3712.6 | 2687.0 | 1270.7 | 1.38x | 2.11x | 2.92x |
| flash | 3889.2 | 2868.4 | 2086.6 | 1.36x | 1.37x | 1.86x |

Largest difference between the three int8 models in any cell: 0.04 %

### Run-to-run spread
Over all int8 models, placements and kernels (warm averages), run 1 and run 2 differ by at most 0.14 us (0.01 %).

### Table 3. float vs int8 with the plain loop (kernel c, warm, us)

| placement | float | ptq8 c | ptq8 simd |
|---|---|---|---|
| sram | 2241.7 | 3268.2 | 638.5 |
| psram | 3971.0 | 3712.6 | 1270.7 |
| flash | 6465.3 | 3889.2 | 2086.6 |

Multiply-adds per inference: 40,640. At 240 MHz, ptq8 kernel c in SRAM is about 19.3 cycles per multiply-add and simd about 3.8 (upper bounds: they include the input conversion and the last layer).

### Table 4. Disagreements with ESP-NN and the score margin (kernel c scores)

One integer step in the last layer's input changes a score by in_scale x w_scale (the 'step').

| model | step | median margin (top1 - top2) | windows disagreeing | of those: margin = 0 (tie) | margin = exactly 1 step | any other margin | ties among agreeing windows |
|---|---|---|---|---|---|---|---|
| ptq8 | 0.00186 | 6.048 | 0 | 0 | 0 | 0 | 0 |
| ptq2 | 0.23638 | 0.473 | 15 | 8 | 7 | 0 | 12 |
| qat2 | 0.26346 | 0.263 | 10 | 4 | 6 | 0 | 13 |

ansi and simd gave identical answers on all 120 windows for every int8 model.

### Per-class accuracy from the board answers (kernel c, 20 windows per gesture)

| model | idle | wave | circle | shake | knock | tilt | overall |
|---|---|---|---|---|---|---|---|
| float | 20/20 | 19/20 | 20/20 | 14/20 | 15/20 | 20/20 | 108/120 |
| ptq2 | 14/20 | 0/20 | 6/20 | 10/20 | 15/20 | 1/20 | 46/120 |
| qat2 | 20/20 | 12/20 | 15/20 | 10/20 | 18/20 | 18/20 | 93/120 |

wrote reports/figures/confusion_float_ptq2_qat2.png
