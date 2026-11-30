# ESP32-S3 deployment notes

Target board: **Freenove ESP32-S3 WROOM CAM** (ESP32-S3-WROOM-1 **N8R8**: 8 MB flash, 8 MB octal PSRAM).

## Files

- `waste_model_int8.tflite` - fully integer-quantized TFLite model, 0.97 MB.
- `waste_model_int8.h` - the same bytes as a C++11 byte array (`waste_model_int8_tflite`, `waste_model_int8_tflite_len`).

## Input / output contract

- Input: `[1, 160, 160, 3]` int8, RGB, raw pixels 0-255.
  - quantization: scale `1.00000000`, zero point `-128`.
  - Quantize with: `q = round(pixel / scale) + zero_point`, clipped to [-128, 127].
- Output: `[1, 4]` int8 probabilities in class order `['metal', 'organic', 'paper', 'plastic']`.
  - dequantize with: `p = (q - (-128)) * 0.00390625`.
- Preprocessing: capture RGB888, center-crop to a square, resize to 160x160.
  Do not apply MobileNetV2 `preprocess_input` manually; rescaling is baked into the model.

## Measured on PC (not on the board)

- INT8 test accuracy: 0.8914 on 442 held-out images.
- Agreement with the float model: 0.9661.
- Model file size: 0.97 MB. With an 8 MB flash board this fits the
  application partition only if a partition table with enough app space is selected; the model
  plus ESP-IDF/Arduino app, camera driver and TFLM runtime must fit together.
- Known TFLM kernels used: ADD, CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, MEAN, MUL, SOFTMAX.
- Ops outside the known TFLM kernel list: none.

## RAM

The activation arena is allocated in PSRAM. The exact arena size depends on the TFLM version and
operator implementations, so measure it on the device with
`MicroInterpreter::arena_used_bytes()` and keep headroom for the camera frame buffers
(typically two or three QVGA RGB565/JPEG buffers). Do not treat any PC-side estimate as verified
on-board RAM usage.

## Not verified

This project did not flash or run the model on ESP32 hardware. Pin mapping, camera driver setup,
partition layout, and arena sizing must be validated on your Freenove board with its official
examples. Keep the web model and this model consistent by preserving class order
`['metal', 'organic', 'paper', 'plastic']` and the same preprocessing.
