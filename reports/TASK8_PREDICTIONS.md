# Task 8 predictions (written BEFORE any board result exists)
**Status: DRAFT. Edit this to what the team really believes, then commit it before `results_*.json` appear. The commit time is the proof.**

Facts from `doorbell_gesture/mlp.h`: layer 0 is 600 x 64 = 38,400 multiply-adds, layer 1 is 2,048, the last layer is 192 and always uses the plain loop. The input normalise-and-quantise step (600 float divides) runs in every kernel, so it limits the speed-up.

| quantity | prediction | reason |
|---|---|---|
| ansi vs c | about 1x (0.8x to 1.3x) | both are plain C loops, no vector instructions |
| simd vs c, whole inference | about 3x to 6x | the S3 vector unit does many int8 multiply-adds per instruction (128-bit registers), but input quantisation and the last layer stay scalar |
| 2-bit vs 8-bit speed | the same | 2-bit weights are stored one per byte, same loop, same bytes |
| simd disagreement with c | a few windows out of 120 | integer multiplier and shift, rounded twice, vs one float multiply |
| 2-bit models disagree more than ptq8 | yes | small score margins mean a +-1 step can flip the answer (to be checked with data) |
