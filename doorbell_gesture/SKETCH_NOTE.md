# Which model is in this sketch?

`doorbell_gesture/` is committed exactly as it was last uploaded to our board.

- `model.h` holds: **qat2** (first line of model.h: `// model.h -- written by export_model.py from model_qat2.npz. Do not edit; export again.`)
- Exported from `model_qat2.npz`, MD5 `268a12d326c7f89f29d7ea6e21db282b`
- Uploaded on 12 Dec 2026 with `arduino-cli` (`esp32:esp32:esp32s3:CDCOnBoot=cdc,PSRAM=opi`), esp32 core `3.3.12`;
  Tools: ESP32S3 Dev Module, USB CDC On Boot Enabled, PSRAM OPI PSRAM
- Sketch change: `Serial.setRxBufferSize(4096);` added before `Serial.begin(921600);` in `setup()`.
- To run another model: `python export_model.py model_<name>.npz`, then upload again.
