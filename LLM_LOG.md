# Bhavanish's entries for LLM_LOG.md (copy into the team's shared LLM_LOG.md)

| date | tool | what I asked | what it said / gave | where it was wrong or I had to check |
|---|---|---|---|---|
| 7 Dec 2026 | Claude | Read the A3/A4 repo and the project brief; help me plan my part (board check, Task 6, Task 7, Q6 to Q8, video) | A runbook, a script that builds the Task 6/7 tables and placement plot from `results_*.json` (recomputes the laptop answers from the `.npz` files with NumPy only), draft Task 7 predictions, a draft of Q6 to Q8 with blanks for our numbers, a video plan | Said the S3 data cache is "32 or 64 KB depending on configuration" and did not know which the Arduino core uses: I must check (TODO). Its predictions (cold slower in flash/PSRAM, not SRAM; PSRAM faster than flash cold) are to be checked against our runs. Pointed out that `model_qat2.npz` is missing and that re-running the notebook could change the models. |
| 7 Dec 2026 | Claude | Gave it our team plan PDF; asked it to match my files to the plan | Added my dates, my review checklist for Kanishk, a sketch note template, one continuous run in the video, and how to find the data cache size in the Arduino core's sdkconfig | Its first video plan suggested speeding up the middle of a run; our plan wants one continuous run. It could not find the Arduino core's cache size online and told me to read it from my installed sdkconfig. |
| | | | | |
| 8 Dec 2026 | Claude | PING timeout, then the stream failing with `got S 0` | First said move the cable to the USB port (fixed PING); then had me run a debug script, read `frames_ok=0`, and said add `Serial.setRxBufferSize(4096)` | Its first fix was only half: PING worked but streaming still failed. It guessed the RX buffer cause ("fairly sure, not certain"); the fix worked. It predicted warm ≈ cold only if the model fits in a 64 KB cache; our sdkconfig says 32 KB, so its first prediction was wrong |

# Anushka's entries (Task 5, Q4, Q5)

| Date | What I asked | What it said | Where it was wrong or needed checking |
|---|---|---|---|
| 3 Dec 2026 | What each line of `fake_quant` does | Line 1 finds the biggest whole number allowed. Line 2 finds how big one step is. Line 3 snaps the number to the nearest step. The last line makes the model use the rounded number when predicting, but learn as if there were no rounding (the "straight-through estimator"). | We checked it with a test file, and all 18 checks passed. |
| 3 Dec 2026 | Why the model files changed when I ran the notebook again | It guessed tiny rounding differences in the computer's maths. We measured the biggest change: about 0.00005. | This was a guess. We never proved the cause. |
| 3 Dec 2026 | Why QAT scored higher (92.5%) than the float model (90%) at 8, 6 and 4 bits | It said it was probably just the extra 15 rounds of training. | It hadn't tested this. When I asked, we trained the float model 15 more rounds without rounding, and it also got 92.5%. So the guess was right, but only proven after testing. |
| 3 Dec 2026 | Why PTQ fails at 2 bits | It said most weights become 0, so the first layer loses almost all its input. | This went too far. When we made only the first layer 2-bit, the model still got 91 of 120 right. The drop comes from all three layers together. |
| 3 Dec 2026 | How to read the confusion matrix | Each row is the real gesture and each column is the guessed gesture, so the diagonal shows correct answers. | No mistake. The totals matched our results (108, 46 and 93). |



# Arya's entries (Tasks 3–4, TODO 1–3, Q2–Q4)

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
