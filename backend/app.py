"""FastAPI backend for the EcoSort waste classifier.

Serves the static frontend, exposes measured model/dataset metadata, persists
user feedback separately from the training data, and provides an optional
server-side INT8 TFLite inference endpoint (the browser uses TF.js by default).

Run:  .venv/Scripts/python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FRONTEND_DIR = ROOT / "frontend"
MODELS_DIR = ROOT / "models"
WEB_MODEL_DIR = MODELS_DIR / "web_model"
TFLITE_PATH = MODELS_DIR / "esp32_model" / "waste_model_int8.tflite"
FEEDBACK_DIR = DATA_DIR / "feedback"
IS_VERCEL = bool(os.getenv("VERCEL"))
FEEDBACK_PATH = Path("/tmp/ecosort_feedback.jsonl") if IS_VERCEL else FEEDBACK_DIR / "feedback.jsonl"

CLASSES = ["metal", "organic", "paper", "plastic"]
DISPLAY_NAMES = {"metal": "Metal", "organic": "Organic", "paper": "Paper", "plastic": "Plastic"}
DEFAULT_THRESHOLD = 0.60
MAX_UPLOAD_BYTES = 12 * 1024 * 1024

FeedbackLabel = Literal["metal", "organic", "paper", "plastic"]

app = FastAPI(title="EcoSort Waste Classification API", version="1.0.0")
feedback_lock = threading.Lock()
_interpreter = None


def read_json(path: Path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def model_info() -> dict:
    info = read_json(DATA_DIR / "model_info.json")
    if not info:
        raise HTTPException(status_code=503, detail="Model metadata not found. Run training/evaluate.py first.")
    export = read_json(DATA_DIR / "export_info.json")
    if export:
        info["export"] = export
    info.setdefault("confidence_threshold", DEFAULT_THRESHOLD)
    return info


class Feedback(BaseModel):
    session_id: str = Field(min_length=4, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    predicted_label: FeedbackLabel
    confidence: float = Field(ge=0.0, le=1.0)
    correct: bool
    true_label: FeedbackLabel | None = None
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    client_time: str | None = Field(default=None, max_length=40)

    @model_validator(mode="after")
    def require_true_label_when_incorrect(self):
        if not self.correct and self.true_label is None:
            raise ValueError("true_label is required when correct is false")
        return self


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "web_model": (WEB_MODEL_DIR / "model.json").exists(),
        "int8_model": TFLITE_PATH.exists(),
        "metrics": (RESULTS_DIR / "evaluation.json").exists(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/model-info")
def get_model_info():
    return model_info()


@app.get("/api/dataset-summary")
def get_dataset_summary():
    summary = read_json(DATA_DIR / "dataset_summary.json")
    if not summary:
        raise HTTPException(status_code=503, detail="Dataset summary not found. Run training/preprocess.py first.")
    return summary


@app.get("/api/metrics")
def get_metrics():
    metrics = read_json(RESULTS_DIR / "evaluation.json")
    if not metrics:
        raise HTTPException(status_code=503, detail="Evaluation metrics not found. Run training/evaluate.py first.")
    return metrics


@app.post("/api/feedback")
def store_feedback(payload: Feedback):
    FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": uuid.uuid4().hex,
        "received_at": datetime.now(timezone.utc).isoformat(),
        **payload.model_dump(),
    }
    with feedback_lock:
        with open(FEEDBACK_PATH, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return {"status": "stored", "id": record["id"]}


@app.get("/api/feedback/stats")
def feedback_stats():
    if not FEEDBACK_PATH.exists():
        return {"total": 0, "correct": 0, "incorrect": 0, "by_predicted_label": {}, "path": str(FEEDBACK_PATH)}
    total = correct = 0
    by_label: dict[str, int] = {}
    with feedback_lock:
        with open(FEEDBACK_PATH, encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                total += 1
                correct += 1 if record.get("correct") else 0
                label = record.get("predicted_label", "unknown")
                by_label[label] = by_label.get(label, 0) + 1
    return {
        "total": total,
        "correct": correct,
        "incorrect": total - correct,
        "feedback_accuracy": (correct / total) if total else None,
        "by_predicted_label": by_label,
        "path": str(FEEDBACK_PATH),
    }


def get_interpreter():
    global _interpreter
    if _interpreter is not None:
        return _interpreter
    if not TFLITE_PATH.exists():
        raise HTTPException(status_code=503, detail="INT8 TFLite model not found. Run training/export_models.py first.")
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter

    interpreter = Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()
    _interpreter = interpreter
    return interpreter


def preprocess_upload(raw: bytes):
    try:
        with Image.open(BytesIO(raw)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = image.size
            side = min(width, height)
            left = (width - side) // 2
            top = (height - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image = image.resize((160, 160), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.float32)
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"Could not decode image: {type(error).__name__}") from error


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)):
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload must be an image")
    raw = await image.read(MAX_UPLOAD_BYTES + 1)
    if not raw:
        raise HTTPException(status_code=400, detail="Empty upload")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image is larger than 12 MB")

    pixels = preprocess_upload(raw)
    interpreter = get_interpreter()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    if np.issubdtype(input_detail["dtype"], np.integer):
        scale, zero_point = input_detail["quantization"]
        quantized = np.clip(np.round(pixels / scale + zero_point), -128, 127).astype(input_detail["dtype"])
        interpreter.set_tensor(input_detail["index"], quantized[np.newaxis, ...])
    else:
        interpreter.set_tensor(input_detail["index"], pixels[np.newaxis, ...])

    interpreter.invoke()
    output = interpreter.get_tensor(output_detail["index"])[0]
    if np.issubdtype(output.dtype, np.integer):
        scale, zero_point = output_detail["quantization"]
        probabilities = (output.astype(np.float32) - zero_point) * scale
    else:
        probabilities = output.astype(np.float32)
    probabilities = np.clip(probabilities, 0.0, 1.0)
    probabilities = probabilities / max(probabilities.sum(), 1e-8)

    threshold = float(model_info().get("confidence_threshold", DEFAULT_THRESHOLD))
    index = int(probabilities.argmax())
    confidence = float(probabilities[index])
    return {
        "predicted_label": CLASSES[index],
        "display_name": DISPLAY_NAMES[CLASSES[index]],
        "confidence": confidence,
        "probabilities": {label: float(probabilities[i]) for i, label in enumerate(CLASSES)},
        "threshold": threshold,
        "uncertain": confidence < threshold,
        "model": "server_int8_tflite",
        "preprocessing": "center-crop square, resize 160x160, RGB raw 0-255",
    }


if not IS_VERCEL:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
if WEB_MODEL_DIR.exists():
    app.mount("/model", StaticFiles(directory=WEB_MODEL_DIR), name="model")
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")