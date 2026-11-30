# EcoSort AI — Edge AI-Powered Intelligent Waste Classification System

A four-class waste classifier trained on the existing project datasets and deployed as:

- a **TensorFlow.js** model running locally in the browser,
- a **FastAPI** web application with an optional INT8 TFLite inference API,
- a full-integer **TFLite Micro** export for the Freenove ESP32-S3 WROOM CAM.

The original files under `Dataset/` are not modified or deleted.

## Measured results

The test-set accuracy, precision, recall and F1 values below were measured by `training/evaluate.py` on the independent **442-image test split**. They are not estimates. Training and validation accuracy come from the selected best checkpoint.

| Metric | Value |
|---|---:|
| Test accuracy | **90.50%** |
| Top-2 accuracy | **98.64%** |
| Macro precision | 90.97% |
| Macro recall | 91.19% |
| Macro F1 | **91.06%** |
| Weighted F1 | 90.46% |
| Training-set accuracy | 95.34% |
| Validation-set accuracy | 91.44% |

### Per-class test results

| Class | Precision | Recall | F1 | Test images |
|---|---:|---:|---:|---:|
| Metal | 89.9% | 88.6% | 89.2% | 140 |
| Organic | 95.5% | 100.0% | 97.7% | 84 |
| Paper | 90.5% | 88.2% | 89.3% | 76 |
| Plastic | 88.0% | 88.0% | 88.0% | 142 |

Confusion matrix, rows = actual class and columns = predicted class:

| Actual \ Predicted | Metal | Organic | Paper | Plastic |
|---|---:|---:|---:|---:|
| Metal | 124 | 2 | 3 | 11 |
| Organic | 0 | 84 | 0 | 0 |
| Paper | 3 | 0 | 67 | 6 |
| Plastic | 11 | 2 | 4 | 125 |

At the default **60% confidence threshold**, 415 of 442 test images were treated as confident predictions. Accuracy on those confident predictions was **93.73%**; 27 images were marked uncertain.

## Dataset

The classifier uses the two existing dataset sources:

| Source | Path | Images | Notes |
|---|---|---:|---|
| Edge Impulse | `Dataset/1` | 560 | Public project 683243, testing split; multi-box labels were normalized |
| RealWaste | `Dataset/realwaste-main/RealWaste` | 2,622 | Metal, Paper, Plastic and Food Organics mapped to the four project classes |

RealWaste citation: Single et al., *MDPI Information* 14(12):633, CC BY-NC-SA 4.0.

### Final class and split counts

| Class | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Metal | 1,049 | 768 | 141 | 140 |
| Organic | 580 | 411 | 85 | 84 |
| Paper | 531 | 379 | 76 | 76 |
| Plastic | 1,022 | 738 | 142 | 142 |
| **Total** | **3,182** | **2,296** | **444** | **442** |

Preprocessing checks found:

- 0 corrupt or unreadable images,
- 0 excluded images,
- 0 exact duplicate groups,
- 469 near-duplicate pairs in 56 groups,
- 0 label/annotation mismatches,
- 0 duplicate groups spanning train/validation/test splits.

The split is approximately 70/15/15 and is created at duplicate-group level. Exact hashes and perceptual dHash groups are kept in one split to reduce leakage. Multi-box Edge Impulse labels such as `organic, organic` are normalized only when every box has the same class.

Generated manifests and reports:

- `data/manifests/all_images.csv`
- `data/manifests/train.csv`
- `data/manifests/val.csv`
- `data/manifests/test.csv`
- `data/dataset_summary.json`
- `results/data_quality_report.json`
- `results/dataset_samples.png`
- `results/dataset_bbox_examples.png`

## Model and training

- Architecture: **MobileNetV2**, width multiplier `alpha=0.5`, ImageNet-pretrained backbone.
- Input: **160 × 160 × 3 RGB**, raw pixel values 0–255.
- Parameters: **711,348**.
- Head: global average pooling → dropout 0.25 → dense softmax with 4 outputs.
- Class order is fixed everywhere: `metal`, `organic`, `paper`, `plastic`.
- Training stage 1: frozen backbone, 10 epochs, learning rate `1e-3`.
- Training stage 2: fine-tuned backbone with BatchNorm frozen, up to 15 epochs, learning rate `2e-5`.
- Class weights, crop/flip/brightness/contrast/saturation augmentation, early stopping, learning-rate reduction and best-checkpoint saving are used.
- MobileNetV2 rescaling is inside the exported model. Do not apply `preprocess_input` again in the browser, API or ESP32 firmware.

Training artifacts:

- `models/best_model.keras` — best checkpoint, including optimizer state.
- `models/final_model.keras` — inference model.
- `results/training_stage1.csv`
- `results/training_stage2.csv`
- `results/training_history.json`
- `results/training_history.png`
- `results/training_config.json`
- `results/training_summary.json`

Evaluation artifacts:

- `results/evaluation.json`
- `results/classification_report.txt`
- `results/confusion_matrix.png`
- `results/sample_predictions.png`
- `data/model_info.json`

## Exported models

### Browser / TensorFlow.js

- Path: `models/web_model/`
- Total size: **2,889,664 bytes (2.89 MB)**.
- Graph input: `[1, 160, 160, 3]`, float32, raw RGB 0–255.
- Graph output: `[1, 4]`, float32 probabilities.
- The browser center-crops a square, resizes to 160 × 160 and runs inference with TensorFlow.js. WEBGL was used during verification.

### ESP32-S3 / INT8 TFLite

- Path: `models/esp32_model/waste_model_int8.tflite`
- C++11 byte array: `models/esp32_model/waste_model_int8.h`
- Model size: **972,624 bytes (0.97 MB)**.
- Input: `[1, 160, 160, 3]`, int8, scale `1.0`, zero point `-128`.
- Output: `[1, 4]`, int8, scale `0.00390625`, zero point `-128`.
- INT8 test accuracy: **89.14%**.
- Agreement with the float model: **96.61%**.
- Serialized operators: `ADD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`, `MEAN`, `MUL`, `SOFTMAX`. These are in the known TensorFlow Lite Micro kernel set.

Quantization formulas:

```text
q = clip(round(pixel / input_scale) + input_zero_point, -128, 127)
p = (q - output_zero_point) * output_scale
```

Target board: **Freenove ESP32-S3 WROOM CAM**, ESP32-S3-WROOM-1 N8R8, 8 MB flash and 8 MB octal PSRAM.

**Hardware verification limit:** the model was converted and evaluated with the TFLite interpreter on a PC, but it was not flashed or run on the ESP32. Confirm the Arduino/ESP-IDF partition size, camera pin mapping, camera driver and TensorFlow Lite Micro arena on the physical board. Measure the arena with `MicroInterpreter::arena_used_bytes()` and leave headroom for camera frame buffers.

See `models/esp32_model/README.md` and `results/tflite_evaluation.json` for the full export contract.

## Project structure

```text
Smart waste segregation/
├── app.py                          # Vercel ASGI entrypoint
├── requirements.txt                # Vercel runtime-only dependencies
├── vercel.json                     # Explicit Python build and routing
├── .vercelignore                   # Vercel deployment exclusions
├── .python-version                 # Vercel Python 3.12
├── Dataset/                         # Original datasets, left untouched
├── data/
│   ├── manifests/                   # all_images, train, val, test CSV files
│   ├── dataset_summary.json
│   ├── model_info.json
│   ├── export_info.json
│   └── feedback/feedback.jsonl      # Created only when feedback is submitted
├── training/
│   ├── common.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── export_models.py
├── models/
│   ├── best_model.keras
│   ├── final_model.keras
│   ├── saved_model/
│   ├── web_model/
│   └── esp32_model/
├── backend/
│   ├── app.py
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   ├── js/app.js
│   ├── favicon.svg
│   └── vendor/tf.min.js             # Local TensorFlow.js runtime
├── results/                         # Measured reports, plots and run logs
└── README.md
```

## Setup on Windows

Python 3.12 is required. The verified environment used Python 3.12.10, TensorFlow 2.18.1 and Keras 3.15.1.

From the project folder:

```bat
cd "D:\VIJAY\Documents\Smart waste segregation"
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.venv\Scripts\python.exe -m pip install --no-deps tensorflowjs==4.22.0
```

`tensorflowjs` is installed with `--no-deps` because its current TensorFlow Decision Forests dependency pins TensorFlow 2.15, while this project uses TensorFlow 2.18. The export script only uses the SavedModel graph converter and stubs the unused Hub/Decision Forests/JAX import paths. `tf_keras==2.18.0` is included in `backend/requirements.txt`.

The trained artifacts are already present. To reproduce the complete pipeline:

```bat
.venv\Scripts\python.exe training\preprocess.py
.venv\Scripts\python.exe training\train.py
.venv\Scripts\python.exe training\evaluate.py
.venv\Scripts\python.exe training\export_models.py
```

The first training run downloads the ImageNet MobileNetV2 weights. This is a pretrained model file, not a replacement dataset.

## Run the web application

Start the FastAPI server after model export:

```bat
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open:

```text
http://localhost:8000
```

The server serves the frontend, TF.js model, result images and JSON APIs from one port. No Node.js build step is required.

### Camera and HTTPS

Browsers only allow camera access in a secure context:

- `http://localhost:8000` works on the same computer.
- `http://127.0.0.1:8000` is also a loopback address, but `localhost` is the clearest option.
- A phone or another computer on the LAN needs an **HTTPS** address with a trusted certificate. Plain `http://<LAN-IP>:8000` is not enough for camera access.
- If permission is denied, allow camera access in the browser site settings and reload the page.

### Application pages

1. **Home** — project overview, four categories, measured test accuracy and model runtime.
2. **Live Detection** — start/stop camera, capture and predict, confidence, all four probabilities, uncertain warning and Yes/No feedback.
3. **Testing** — session totals, per-category counts, confidence distribution, recent predictions and server feedback statistics.
4. **Dataset & Model** — actual dataset counts, quality checks, per-class metrics, confusion matrix, training history and export details.

The confidence threshold is adjustable from 30% to 95%, with 60% as the default. Below the threshold the app shows:

> Uncertain prediction. Please try another image.

Session history is kept in browser `sessionStorage`. The selected threshold is kept in `localStorage`. Feedback is appended to `data/feedback/feedback.jsonl` and is **not** used to retrain the model automatically.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Server and model availability |
| GET | `/api/model-info` | Classes, preprocessing, measured metrics and export metadata |
| GET | `/api/dataset-summary` | Dataset counts, duplicates, exclusions and leakage checks |
| GET | `/api/metrics` | Independent test-set evaluation |
| POST | `/api/feedback` | Validate and store user feedback |
| GET | `/api/feedback/stats` | Stored feedback totals |
| POST | `/api/predict` | Optional server-side INT8 TFLite image inference |

Example server-side prediction request:

```bat
curl -X POST http://127.0.0.1:8000/api/predict ^
  -F "image=@path\to\waste_image.jpg"
```

## Verification performed

- Dataset scan, duplicate grouping and leakage checks completed with 0 exclusions and 0 cross-split duplicate groups.
- Best Keras model loaded successfully and was evaluated on the independent test split.
- TF.js graph model loaded in Qoder Browser with the WEBGL backend.
- TF.js inference correctly classified real test images from all four classes.
- INT8 TFLite API inference correctly classified real test images from all four classes.
- FastAPI health, model metadata, dataset summary, metrics, prediction and feedback endpoints were tested.
- Home and Live Detection pages rendered successfully; the camera-permission-denied message was verified.
- Physical webcam capture was not verified because camera permission was unavailable in the test browser. A synthetic canvas-stream test stalled the Qoder browser tab and is not counted as a passing camera test.
- ESP32 hardware execution, flash usage and PSRAM arena usage remain to be verified on the physical board.
- The Vercel entrypoint, configuration and local routes were validated; the live Vercel deployment was not redeployed from this environment.

## Deploy to Vercel

The repository root contains `app.py`, which exposes the existing FastAPI application to Vercel. The root `requirements.txt` installs only runtime dependencies; `backend/requirements.txt` remains the full local training environment. `.python-version` selects Python 3.12, `vercel.json` explicitly builds `app.py` with `@vercel/python` and routes every request to it, and `.vercelignore` excludes the original dataset, virtual environment, training scripts, manifests and large Keras checkpoints from deployment.

In the Vercel project settings:

- **Root Directory:** leave blank when this repository is the project root.
- **Framework Preset:** FastAPI; Vercel detects it from `requirements.txt` and `app.py`.
- **Build Command / Output Directory:** leave the defaults blank.
- **Install Command:** leave the default so Vercel uses the root `requirements.txt`.

Push these deployment files to the connected GitHub repository and redeploy. The function bundle includes the frontend, TF.js model, JSON metadata, result images and INT8 TFLite model. Browser inference still uses TF.js; `/api/predict` uses the lightweight `ai-edge-litert` package on Vercel.

**Vercel storage limit:** serverless filesystems are ephemeral. On Vercel, feedback is written to `/tmp/ecosort_feedback.jsonl` and can disappear between invocations. Local runs continue to use `data/feedback/feedback.jsonl`. Use Vercel Blob or a database if durable hosted feedback storage is required.

## Important limitations

- The model classifies one dominant waste object per image; it is not a multi-object detector.
- Accuracy varies with lighting, background, object condition, occlusion and camera quality.
- Metal and plastic are the main source of confusion in the measured test set.
- Feedback is stored for review only. Retraining requires an explicit new preprocessing/training/evaluation cycle and a fresh independent test split.
