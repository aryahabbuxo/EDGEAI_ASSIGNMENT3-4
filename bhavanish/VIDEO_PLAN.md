# Video plan (3 to 5 minutes), Team 5. Bhavanish records (Dec 11 to 12), Anushka edits

Required by the brief: the board running at least **ptq2** and **qat2**, **INFO showing each**,
and **run_on_board.py finishing**. **Every member speaks.** Share from Google Drive, "anyone with the link".

## Recording setup
- Screen recorder (OBS, or Win+G on Windows) for the terminal and Arduino IDE; phone camera
  for the board itself (one short shot of the board plugged in, LED on).
- Big terminal font (20+ pt). Close other apps.
- The team plan asks for **one continuous board run**: export → upload → INFO → `run_on_board.py`
  finishing, for ptq2 and for qat2, with **no cuts inside a run**. A run takes a minute or two;
  talk over it (what the board is doing right now) instead of cutting. Tell Anushka not to cut it.
- Do not let the video run overwrite the measured results: run it in a copy of the repo folder, or
  copy `results_*.json` aside first and put them back afterwards.
- Rehearse once. Do the real measurement runs first; the video run is an extra run.

## Script (about 4 minutes)

| time | who | on screen | what they say (in their own words) |
|---|---|---|---|
| 0:00 to 0:30 | Kanishk | gesture plot | Team, the problem, the six gestures, float model 0.900 on 120 windows |
| 0:30 to 1:10 | Arya | notebook, TODO 1 to 3 + PTQ table | what our quantiser does; 8 to 4 bit = 0.900, 2 bit collapses to 0.383 |
| 1:10 to 1:40 | Anushka | PTQ vs QAT plot | why QAT rescues 2-bit (straight-through estimator) |
| 1:40 to 2:10 | Bhavanish | board + Arduino IDE | `export_model.py model_ptq2.npz` → upload → `board_link.py info` showing **model=ptq2** |
| 2:10 to 2:50 | Bhavanish | terminal | `run_on_board.py` on ptq2 finishing: board accuracy, same answers as our Python |
| 2:50 to 3:30 | Bhavanish | terminal | same for **qat2**: INFO shows model=qat2, run finishes; then the placement plot: warm hardly depends on place, cold does |
| 3:30 to 4:10 | Kanishk | Task 8 table | c vs ansi vs simd speed-up, why a few answers differ |
| 4:10 to 4:40 | Anushka | verdict plot | what we would ship, where it lives, which kernel |

Swap lines between people if the team prefers, but keep the three things the brief requires.

## Before submitting
- Open the Drive link in an incognito window and play it (plan checklist).
- 3 to 5 minutes, every member speaks.
