# Task 7 predictions (written BEFORE any board result for our own models)

**Status: DRAFT. Change anything I do not actually believe, then commit before the first real
`run_on_board.py`. The commit time is the proof.**

Facts used (from `mlp.h`, `doorbell_gesture.ino`, `export_model.py`, our `.npz` files):

- Weights + biases: int8 models (ptq8, ptq2, qat2) **41,048 bytes**; float **162,968 bytes**.
  2-bit models are stored one weight per byte, so they are exactly as big as ptq8.
- One inference reads every weight once: about 41,000 multiply-adds.
- `PLACE sram` / `PLACE psram` copy the weights with `heap_caps_aligned_alloc`; flash is where the
  upload put them. Flash and PSRAM are both read through the S3's data cache; internal SRAM is
  read directly with no cache in between.
- `cold=1` reads a 256 KB buffer in PSRAM before every inference to push the weights out of the cache.
- ESP32-S3 data cache: the hardware allows 32 KB or 64 KB; the Arduino core's `sdkconfig` fixes which
  (RUNBOOK section 1, step 5). Ours: [ ] KB, line size [ ] bytes. Source: [file path, core version].

| quantity | prediction | reason | measured (fill in) | right? why not? |
|---|---|---|---|---|
| int8 models fit in SRAM | yes | 41 KB is far below the ~300 KB of free internal heap we expect |  |  |
| float model fits in SRAM | probably yes, but it depends on the largest free block | 163 KB needs one block that big; the free heap is split up |  |  |
| int8, warm: flash vs sram vs psram | all within a few % | 41 KB fits in a 64 KB cache, so after the first run every weight is a cache hit wherever it lives |  |  |
| int8, cold, sram | about the same as warm sram | SRAM is not behind the cache, so emptying the cache changes nothing for the weights |  |  |
| int8, cold, flash and psram | clearly slower than warm, maybe 1.5x to 3x | every weight cache line must be fetched again over the external bus |  |  |
| cold psram vs cold flash | psram faster | on the N16R8 the PSRAM is octal (8 data lines), the flash is quad (4 lines) |  |  |
| float, warm, flash/psram vs sram | flash and psram slower even warm | 163 KB is bigger than the cache, so even warm runs keep missing |  |  |
| float vs int8, any place | float several times slower | 4x the bytes, float maths instead of int8 |  |  |
| ptq2 vs ptq8 time | the same | same bytes, same loop: the value of a weight does not change the work |  |  |
| run-to-run spread, warm | below 2% | same code, same data, nothing else running |  |  |
| run-to-run spread, cold | larger than warm | depends on bus timing and what the eviction left in the cache |  |  |
| inside one run: max much higher than min | yes, a few outliers | interrupts (USB, the RTOS tick) land inside some inferences |  |  |
