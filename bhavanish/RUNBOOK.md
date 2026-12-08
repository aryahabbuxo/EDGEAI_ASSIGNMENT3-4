# Bhavanish's runbook: day-one board check, Task 6, Task 7 (Team 5, Edgy)

My part: day-one board check · Task 6 (export, upload and run all four models) and Q6 ·
Task 7 (placement, warm vs cold, run-to-run spread) and Q7, Q8 · the video recording.

Deadline for A3/A4: **Sunday 13 December 2026, 11:59 PM.** Team submit target: **Sat 12 Dec**.

## My dates (from the team plan)

| when | what | depends on |
|---|---|---|
| Dec 3 to 4 (**overdue, do it now**) | day-one board check with the demo model | nothing |
| Dec 8 to 9 | Task 6: export, upload, run all four models (twice each) | Anushka's four `.npz` files (due Dec 8) |
| Dec 9 to 10 | Task 7: placement tables, plot, Q6 to Q8 | my results files |
| Dec 9 (as soon as they exist) | hand the four `results_*.json` to Kanishk (Task 8) and Anushka (Task 9) | my runs; **I am on the critical path** |
| Dec 11 to 12 | record the video (Anushka edits) | everything above |
| any time | review Kanishk's slice (section 6) | his drafts |

---

## 0. Blocker to sort out with the team now

`model_qat2.npz` **does not exist yet**. It needs TODO 4 (`fake_quant`, Anushka) and the QAT cell
(Task 5) to run, which needs PyTorch (Colab is fine). Until then I can measure float, ptq8 and ptq2 only.

**Danger:** re-running the notebook on another machine (Colab vs a laptop, another PyTorch
version) can give a slightly different float model, and so different ptq8/ptq2 files. Board results
are only valid for the exact `.npz` that was uploaded. So:

1. Agree on ONE final notebook run that produces all four `.npz` files (after TODO 4 is in).
2. Write down their hashes (`certutil -hashfile model_ptq8.npz MD5` on Windows, `md5sum` on Linux/Mac).
   The files in the repo today are:
   ```
   3813515e8c2aefc05cb0bf61fdb55023  model_float.npz
   c60cdaa8c4873f448af173fd104ddd51  model_ptq8.npz
   b9bb646c395d43bf670d9a3c8c1bbffb  model_ptq2.npz
   ```
3. If any hash changes later, **all four board runs must be redone**.

Measuring the three existing models now is still worth it: it is practice, it finds board problems
early, and if the hashes do not change, the runs are already final.

---

## 1. Day-one board check (do this today, with the demo model)

1. Python 3.10 to 3.12: `pip install numpy pyserial matplotlib` (torch only needed for the notebook).
2. Arduino IDE, **esp32 by Espressif Systems 3.x**. Open `doorbell_gesture/doorbell_gesture.ino`.
   Tools: Board **ESP32S3 Dev Module** · USB CDC On Boot **Enabled** · PSRAM **OPI PSRAM**.
   Use the USB port labelled **USB** (native) or **UART/COM**, whichever shows up; note which one worked.
3. Upload. Then from the repo root:
   ```
   python board_link.py ports
   python board_link.py --port <PORT> info
   python run_on_board.py --team 5 --port <PORT>
   ```
   Expect `model demo`, `psram_size` around 8 MB, `cpu_mhz 240`, then accuracy and timing lines.
   **Delete `results_demo.json` afterwards** (never report the demo model).
4. Screenshot the INFO output. Write anything that went wrong in `reports/WHAT_BROKE.md`
   (date, what I did, exact error text, cause, fix).

5. **Look up the data cache size for our exact build** (the plan asks for it with a source). The
   S3 hardware supports a 32 KB or 64 KB data cache; which one we get is fixed by the Arduino core's
   precompiled `sdkconfig`. Search that file on my laptop:
   - Windows: `%LOCALAPPDATA%\Arduino15\packages\esp32\tools\esp32-arduino-libs\<version>\esp32s3\sdkconfig`
   - Mac: `~/Library/Arduino15/packages/esp32/tools/esp32-arduino-libs/<version>/esp32s3/sdkconfig`
   - Linux: `~/.arduino15/packages/esp32/tools/esp32-arduino-libs/<version>/esp32s3/sdkconfig`

   Open it and search `DATA_CACHE`: the line `CONFIG_ESP32S3_DATA_CACHE_64KB=y` (or `_32KB=y`) is the
   size, and `CONFIG_ESP32S3_DATA_CACHE_LINE_32B=y` (or `_64B`) is the line size. Quote the file path
   and core version as the source in Q7. (The 32 KB / 64 KB option itself is in the ESP32-S3
   Technical Reference Manual, chapter "Cache".)

Common problems: `no PONG` = wrong port, charge-only cable, or USB CDC On Boot not enabled.
`cold=1 needs PSRAM` = PSRAM not set to OPI PSRAM; set it and upload again.

---

## 2. Before any board result: commit the Task 7 predictions

Edit `bhavanish/TASK7_PREDICTIONS.md` to what I really believe, then **commit and push it before the
first real run**. The commit time is the proof (Kanishk did the same for Task 8).

---

## 3. Task 6 + Task 7: the loop, once per model, TWO runs each

For `float`, `ptq8`, `ptq2`, `qat2`, one at a time:

```
python export_model.py model_ptq8.npz
```
→ **upload the sketch again in the Arduino IDE** (exporting only rewrites model.h; the board still
has the old model until you upload) →
```
python board_link.py --port <PORT> info          # must say model=ptq8. Screenshot it.
python run_on_board.py --team 5 --port <PORT>    # run 1
```
Save a copy of run 1, then run again for the run-to-run spread:

Windows (cmd/PowerShell):
```
mkdir runs
copy results_ptq8.json runs\results_ptq8_run1.json
python run_on_board.py --team 5 --port <PORT>    # run 2
copy results_ptq8.json runs\results_ptq8_run2.json
```
Mac/Linux: same with `cp` and `runs/`.

For a fairer spread, unplug and re-plug the board (or press RESET) between run 1 and run 2,
so the second run is a fresh boot and not just a repeat inside one session.

Keep the terminal output of every run (copy-paste into `runs/log_<model>.txt`): the
`ERR place=sram ...` line, if any, is a Task 7 **result** (how much was needed, how much was free).

Expected sizes (from the model files): int8 models **41,048 bytes** of weights + biases
(40,640 int8 weights + 102 int32 biases); float **162,968 bytes**.

---

## 4. Tables, plot, notebook

```
python bhavanish/bhavanish_tasks_6_7.py --team 5
```
Writes `bhavanish/tables_task6_7.md` (Task 6 table, memory table, Task 7 table with min..max of runs
and spread, jitter table) and `reports/figures/placement.png`. Paste the tables into `REPORT.md`
sections "Task 6" and "Task 7", and the figure into "Figure 3: Placement" with a caption that
states the finding.

The notebook's own Task 6 and 7 cells (which need the trained models in memory) read
`results_<model>.json` from the repo root: those are the latest run of each model. Run them
too in the final notebook, so the submitted notebook has outputs.

Then fill in `bhavanish/Q6_Q7_Q8.md` with the measured numbers (every `[ ]` is a number to fill
in from the tables).

---

## 5. What goes on GitHub from my part

- `results_float.json`, `results_ptq8.json`, `results_ptq2.json`, `results_qat2.json` (root)
- `runs/` (all runs + logs)
- `doorbell_gesture/` **exactly as uploaded**, plus `doorbell_gesture/SKETCH_NOTE.md` saying which
  model its `model.h` holds (template in `bhavanish/SKETCH_NOTE.md`; fill in the first line of
  `model.h` and its MD5)
- `reports/figures/placement.png`, `bhavanish/`
- my entries in `LLM_LOG.md`, my rows in `reports/WHAT_BROKE.md`, my two lines in "who did what"

---

## 6. My review of Kanishk's slice (I am his named reviewer)

Tasks 1, 2, 8, Q1, Q9 to Q11, the PDF and the what-broke log. Check, and write comments, not fixes:

- [ ] Every number in Q1 / Task 2 matches the notebook output (float 0.900 = 108/120, 40,742 params, 162,968 bytes)
- [ ] Task 8 table built by his cell C from **my** `results_*.json`, not typed by hand
- [ ] Task 8 predictions were committed before my results files (compare git commit times)
- [ ] Q9 gives simd/c as a ratio and says whether ansi is about as fast as c
- [ ] Q10 claim "2-bit disagrees more" is backed by the agreement counts, not assumed
- [ ] Q11: float + ansi/simd gives `ERR ... ESP-NN only runs int8 layers` (this is in my run logs)
- [ ] PDF: four figures with finding captions, tables from tasks 6 to 9, Q1 to Q13, who did what, LLM log
