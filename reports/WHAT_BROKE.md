# What broke, and how we fixed it
One row per problem. Add rows at the bottom. Always paste the exact error text, the cause, and the fix.

| date | who | what I did | error text | cause | fix |
|---|---|---|---|---|---|
| 3 Dec | Kanishk | reviewed (`doorbell_gesture.ipynb`)  after running it | No error shown. The saved source of the TODO 2a/2b, TODO 3 and TODO 4 cells contained `raise NotImplementedError("TODO 2a: calibrate")` and similar, yet those cells had outputs | Unknown. It did not contain the finished code. | Stopped using that copy and worked from Arya's repo notebook, which has TODO 1 to 3 filled in and passing the checks |
| 8 Dec | Bhavanish | `board_link.py --port /dev/ttyACM0 info` after uploading | `TimeoutError: no answer to 'PING'` | cable in the UART port (CH343, "USB Single Serial"), but USB CDC On Boot = Enabled sends `Serial` to the native USB port | moved the cable to the port marked USB ("USB JTAG/serial debug unit") |
| 8 Dec | Bhavanish | `run_on_board.py` with the demo model | `OSError: expected prediction 0, got S 0`; board summary `why=timeout frames_ok=0 bad_crc=0` (found with `bhavanish/debug_stream.py`) | the 1,213-byte window frame never fully arrived over native USB: the default receive buffer is too small and bytes were lost | `Serial.setRxBufferSize(4096)` before `Serial.begin()` in `setup()`; costs 3,976 bytes of SRAM (sram_free 338,256 to 334,280) |
| 8 Dec | Bhavanish | pasted export + info + run + cp in one go | INFO showed `model ptq8` after exporting ptq2; `cp: cannot stat 'results_ptq2.json'` | the commands ran before I uploaded the new model.h in the Arduino IDE | deleted the wrong log, uploaded, checked INFO, then ran; now always check INFO before a run |
| 3 Dec | Arya | ran the notebook with nbconvert from outside its folder | `ModuleNotFoundError: No module named 'team_motion'` | Python looks for team_motion.py in the folder it runs from | run from the repo folder |
| 3 Dec | Arya | `pip install` on Python 3.14 | no error, but the README says 3.10–3.12 | newer Python than tested | all packages installed; 28/28 tests confirm it works |
| 3 Dec | Arya | re-ran training on another laptop | models differed by about 0.00005 (same accuracy) | tiny floating-point differences between machines | final 4 models taken from one run (Anushka's) |
