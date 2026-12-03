# Kanishk's slice: drafts for the report (Team 5)


## Task 1: Q1 (numbers measured on all 600 training windows, team 5 data)

| gesture | what you see | measured |
|---|---|---|
| idle | flat lines; only small noise and drift | peak motion in accel 0.08 g, gyro about 5 deg/s |
| wave | smooth side-to-side sine, about 2 cycles per second, mostly gyro z and accel x | peak accel 0.57 g, gyro 98 deg/s |
| circle | two axes in a smooth sine, 90 degrees out of phase (x and y trade off), slow | peak accel 0.47 g, gyro only 32 deg/s |
| shake | fast, large oscillation, 5 to 6 cycles per second, on all axes | peak accel 2.2 g, gyro 206 deg/s; the only class where \|a\| leaves 1 g on average (1.32 g) |
| knock | flat, then 2 to 4 sharp spikes that ring down in under 0.2 s, mostly accel z | peak accel 2.5 g but gyro only 103 deg/s; plotted example has 2 knocks near 0.6 s and 0.85 s |
| tilt | no oscillation at all; the gravity direction changes slowly, accel axes cross over | gravity direction turns about 109 degrees (median); every other gesture is under 5 degrees |

**Knock vs shake:** both reach 2 g or more, but a shake is a long run of repeated cycles at 5 to 6 Hz that fills most of the window with gyro swings of 200+ deg/s, while a knock is 2 to 4 short bursts separated by quiet, with small gyro.

**Tilt vs everything else:** it is the only gesture where the baseline (gravity) moves. Peak acceleration is moderate (about 1 g change), but it is slow and one-directional, and one gyro axis shows a single smooth hump instead of a repeating wave.

**Why accel is never zero when idle:** gravity always pulls with 1 g (8192 counts). Across idle windows the magnitude is 1.00 g. Which axes show it depends on how the sensor sits in the hand (in the plotted idle window: x = -0.3, y = 0.55, z = 0.7 g), plus a small sensor bias and noise.

Extra figure: `gestures_3_per_class.png` (three windows per gesture, shows orientation and timing are random so the class is not "one fixed shape").

## Task 2: what to record from your notebook run

- Float accuracy on 120 windows: ___ / 120 = ___ (1 window = 0.83 points, so differences of 1 to 2 windows are noise)
- 40,742 parameters = 162,968 bytes as float32
- Confusion matrix + per-class accuracy: Cell A in `kanishk_cells.py`
- Write one sentence on which gestures the float model confuses (expect pairs with similar energy, like wave/circle or knock/shake; read it off your matrix, do not guess)

## Task 8: predictions to write BEFORE the board numbers arrive

Facts from `mlp.h`: layer 0 is 600 x 64 = 38,400 multiply-adds, layer 1 is 2,048, last layer is 192 and always uses the plain loop. The input normalise-and-quantise step (600 float divides) runs in every kernel, so it limits the speed-up.

| quantity | prediction | reason |
|---|---|---|
| ansi vs c | about 1x (0.8x to 1.3x) | both are plain C loops; no vector instructions |
| simd vs c (whole inference) | about 3x to 6x | S3 vector unit does 16 int8 MACs per instruction (128-bit registers), but input quantisation and the last layer stay scalar |
| simd vs c (layer 0 alone) | up to about 10x | the big layer is where vectors help most |
| 2-bit vs 8-bit speed | the same | stored one weight per byte, same loop, same bytes |
| simd disagreement with c | a few windows out of 120 | different rounding (integer multiplier and shift, rounded twice) |
| 2-bit models disagree more than ptq8 | yes | see Q10 note below |

These are estimates from the code, not measurements. Edit them to what your team actually believes, then fill the table in with Cell C output:

| model | predicted simd/c | measured simd/c | predicted ansi/c | measured ansi/c | simd agrees with c | why we were wrong (if we were) |
|---|---|---|---|---|---|---|
| ptq8 | | | | | /120 | |
| ptq2 | | | | | /120 | |
| qat2 | | | | | /120 | |

## Q9, Q10, Q11 skeletons

**Q9.** simd is ___x faster than c on ptq8 (warm, SRAM). ansi is ___x vs c. If ansi is about as fast as c, the library alone adds nothing and the gain is from the S3 vector instructions: one instruction multiplies-and-adds many int8 values at once (check the register width in the S3 manual and name the source).

**Q10.** ESP-NN turns the float requantise factor into an int32 multiplier plus a shift and rounds in two steps. Our loop does one float multiply and one `floor(x + 0.5)`. So an activation can be off by one step on a few values. That only changes the answer when the top two scores are close. **Check this with data, not just the textbook line:** Cell C prints the score margin of the windows that disagree versus all windows. If the disagreeing windows have smaller margins, say so with the numbers. The 2-bit models likely have smaller margins (only three weight levels, weaker scores), which would explain more disagreement; if your data shows something different, report what the data shows.

**Q11.** `esp_nn_fully_connected_s8_*` only takes int8 inputs, int8 weights and an int32 bias. The float model has float weights, so there is nothing for ESP-NN to run. The board replies with an error, and `run_on_board.py` skips it. This is a result, not a bug.


## Things to check with the team (found while reading the kit)

1. `run_on_board.py` writes `results_<model>.json`, so running it a second time overwrites the first run. The plan wants two runs per model to show the spread. Bhavanish should rename run 1 to `results_<model>_run1.json` before run 2 (the notebook only reads `results_<model>.json`, so keep the final run there).
2. The notebook's Task 8 cell takes SRAM times and falls back to flash. If some model did not fit in SRAM, say which placement your Task 8 numbers used.
3. Task 8 needs all of Bhavanish's int8 files (`ptq8`, `ptq2`, `qat2`); the float file has no `ansi` or `simd` entries.
