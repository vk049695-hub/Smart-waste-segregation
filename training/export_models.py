"""Phase 3: export the trained model for the browser (TF.js) and ESP32 (INT8).

Artifacts:
  models/saved_model/                  TensorFlow SavedModel (source for conversions)
  models/web_model/model.json + bins   TensorFlow.js graph model
  models/esp32_model/waste_model_int8.tflite
  models/esp32_model/waste_model_int8.h
  results/tflite_evaluation.json       INT8 accuracy measured on the test split
  data/export_info.json                sizes/quantization for the web UI

Run:  .venv/Scripts/python.exe training/export_models.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES,
    DATA_DIR,
    IMG_SIZE,
    MANIFEST_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    ROOT,
    SEED,
    build_tf_dataset,
    load_image_array,
    read_json,
    read_manifest,
    set_seed,
    write_json,
)

TFLM_KNOWN_KERNELS = {
    "ADD",
    "AVERAGE_POOL_2D",
    "CONCATENATION",
    "CONV_2D",
    "DEPTHWISE_CONV_2D",
    "DEQUANTIZE",
    "FULLY_CONNECTED",
    "HARD_SWISH",
    "LOGISTIC",
    "MEAN",
    "MUL",
    "PAD",
    "QUANTIZE",
    "RELU",
    "RELU6",
    "RESHAPE",
    "SOFTMAX",
    "SUB",
    "TANH",
    "TRANSPOSE",
}


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def export_saved_model(model, directory: Path) -> str:
    import tensorflow as tf

    if directory.exists():
        shutil.rmtree(directory)
    model.export(directory, format="tf_saved_model")
    signatures = list(tf.saved_model.load(str(directory)).signatures.keys())
    if not signatures:
        raise RuntimeError("Exported SavedModel has no serving signatures")
    signature = "serving_default" if "serving_default" in signatures else signatures[0]
    print(f"  SavedModel: {directory.relative_to(ROOT)} (signature: {signature})")
    return signature


def export_tfjs(saved_model_dir: Path, output_dir: Path, signature: str) -> None:
    # tensorflowjs eagerly imports optional Hub/TFDF/JAX paths; TFDF 1.8.1 pins TF 2.15.
    # This graph uses none of them, so stub only those unused imports.
    for module_name in ("tensorflow_decision_forests", "tensorflow_hub"):
        sys.modules.setdefault(module_name, types.ModuleType(module_name))
    jax_module_name = "tensorflowjs.converters.jax_conversion"
    if jax_module_name not in sys.modules:
        jax_module = types.ModuleType(jax_module_name)

        def unavailable_jax_conversion(*args, **kwargs):
            raise RuntimeError("JAX conversion is not used by the waste classifier export")

        jax_module.convert_jax = unavailable_jax_conversion
        sys.modules[jax_module_name] = jax_module

    from tensorflowjs.converters.tf_saved_model_conversion_v2 import convert_tf_saved_model

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)
    convert_tf_saved_model(
        str(saved_model_dir),
        str(output_dir),
        signature_def=signature,
        saved_model_tags="serve",
    )
    model_json = output_dir / "model.json"
    if not model_json.exists():
        raise RuntimeError("TF.js conversion produced no model.json")
    size = sum(path.stat().st_size for path in output_dir.iterdir() if path.is_file())
    print(f"  TF.js model: {output_dir.relative_to(ROOT)} ({size / 1e6:.2f} MB)")


def representative_dataset(train_rows: list[dict], limit: int = 300):
    rng = __import__("random").Random(SEED)
    selected = rng.sample(train_rows, min(limit, len(train_rows)))
    for row in selected:
        image = load_image_array(ROOT / row["path"]).astype(np.float32)
        yield [image[np.newaxis, ...]]


def convert_int8(saved_model_dir: Path, output_path: Path, train_rows: list[dict]):
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    converter.representative_dataset = lambda: representative_dataset(train_rows)
    payload = converter.convert()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(payload)
    print(f"  INT8 TFLite: {output_path.relative_to(ROOT)} ({len(payload) / 1e6:.2f} MB)")
    return payload


def tflite_op_counts(payload: bytes) -> dict[str, int]:
    from tensorflow.lite.python import schema_py_generated as schema

    model = schema.Model.GetRootAsModel(bytearray(payload), 0)
    builtin_names = {
        getattr(schema.BuiltinOperator, name): name
        for name in dir(schema.BuiltinOperator)
        if name.isupper() and isinstance(getattr(schema.BuiltinOperator, name), int)
    }
    counts: dict[str, int] = {}
    for subgraph_index in range(model.SubgraphsLength()):
        subgraph = model.Subgraphs(subgraph_index)
        for operator_index in range(subgraph.OperatorsLength()):
            operator = subgraph.Operators(operator_index)
            op_code = model.OperatorCodes(operator.OpcodeIndex())
            custom_code = op_code.CustomCode()
            name = (
                custom_code.decode("utf-8", errors="replace")
                if custom_code
                else builtin_names.get(op_code.BuiltinCode(), f"UNKNOWN_{op_code.BuiltinCode()}")
            )
            counts[name] = counts.get(name, 0) + 1
    return counts


def evaluate_int8(tflite_path: Path, test_rows: list[dict], float_probabilities: np.ndarray):
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    input_scale, input_zero = input_detail["quantization"]
    output_scale, output_zero = output_detail["quantization"]
    input_shape = input_detail["shape"]
    if int(input_shape[1]) != IMG_SIZE or int(input_shape[2]) != IMG_SIZE:
        raise RuntimeError(f"Unexpected TFLite input shape {input_shape}")

    int8_probabilities = np.zeros((len(test_rows), len(CLASSES)), dtype=np.float32)
    for index, row in enumerate(test_rows):
        image = load_image_array(ROOT / row["path"]).astype(np.float32)
        quantized = np.clip(np.round(image / input_scale + input_zero), -128, 127).astype(np.int8)
        interpreter.set_tensor(input_detail["index"], quantized[np.newaxis, ...])
        interpreter.invoke()
        output = interpreter.get_tensor(output_detail["index"])[0].astype(np.float32)
        int8_probabilities[index] = (output - output_zero) * output_scale

    labels = np.asarray([CLASSES.index(row["label"]) for row in test_rows])
    int8_predicted = int8_probabilities.argmax(axis=1)
    float_predicted = float_probabilities.argmax(axis=1)
    accuracy = float((int8_predicted == labels).mean())
    agreement = float((int8_predicted == float_predicted).mean())
    max_probability_difference = float(np.abs(int8_probabilities - float_probabilities).max())

    # Read the serialized model so Python XNNPACK delegate nodes are not mistaken for TFLM ops.
    op_counts = tflite_op_counts(tflite_path.read_bytes())
    unsupported = sorted(set(op_counts) - TFLM_KNOWN_KERNELS)

    payload = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "tflite_path": tflite_path.relative_to(ROOT).as_posix(),
        "tflite_size_bytes": tflite_path.stat().st_size,
        "test_images": len(test_rows),
        "int8_accuracy": accuracy,
        "float_accuracy": float((float_predicted == labels).mean()),
        "prediction_agreement": agreement,
        "max_probability_difference": max_probability_difference,
        "input": {
            "shape": [int(value) if value else 1 for value in input_shape],
            "dtype": str(input_detail["dtype"].__name__),
            "scale": float(input_scale),
            "zero_point": int(input_zero),
        },
        "output": {
            "shape": [int(value) for value in output_detail["shape"]],
            "dtype": str(output_detail["dtype"].__name__),
            "scale": float(output_scale),
            "zero_point": int(output_zero),
            "class_order": CLASSES,
        },
        "ops": {"counts": op_counts, "unique": sorted(op_counts), "outside_known_tflm_set": unsupported},
        "verification_scope": (
            "INT8 accuracy is measured with the TFLite Python interpreter on the held-out "
            "test split. It is not a measurement on ESP32 hardware."
        ),
    }
    write_json(RESULTS_DIR / "tflite_evaluation.json", payload)
    return payload, int8_probabilities


def write_c_header(payload: bytes, output: Path, symbol: str = "waste_model_int8_tflite") -> None:
    lines = [
        "// Auto-generated from waste_model_int8.tflite. Do not edit by hand.",
        "// Full-integer quantized model for TensorFlow Lite Micro.",
        "#ifndef WASTE_MODEL_INT8_H",
        "#define WASTE_MODEL_INT8_H",
        "",
        f"alignas(16) const unsigned char {symbol}[] = {{",
    ]
    per_line = 12
    for start in range(0, len(payload), per_line):
        chunk = payload[start : start + per_line]
        lines.append("    " + ", ".join(f"0x{byte:02x}" for byte in chunk) + ",")
    lines += [
        "};",
        f"const unsigned int {symbol}_len = {len(payload)};",
        "",
        "#endif  // WASTE_MODEL_INT8_H",
        "",
    ]
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-tfjs", action="store_true")
    args = parser.parse_args()

    import tensorflow as tf
    from tensorflow import keras

    set_seed()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = MODELS_DIR / "best_model.keras"
    if not best_path.exists():
        raise SystemExit("models/best_model.keras not found. Run training/train.py first.")
    model = keras.models.load_model(best_path, compile=False)

    train_rows = read_manifest(MANIFEST_DIR / "train.csv")
    test_rows = read_manifest(MANIFEST_DIR / "test.csv")
    if not train_rows or not test_rows:
        raise SystemExit("Manifests missing. Run training/preprocess.py first.")

    print("Computing float reference predictions on the test split...")
    float_probabilities = model.predict(
        build_tf_dataset(test_rows, training=False, batch_size=64), verbose=0
    )

    print("Exporting SavedModel...")
    saved_model_dir = MODELS_DIR / "saved_model"
    signature = export_saved_model(model, saved_model_dir)

    if not args.skip_tfjs:
        print("Converting to TensorFlow.js...")
        export_tfjs(saved_model_dir, MODELS_DIR / "web_model", signature)

    print("Converting to full-integer INT8 TFLite...")
    esp_dir = MODELS_DIR / "esp32_model"
    tflite_path = esp_dir / "waste_model_int8.tflite"
    tflite_payload = convert_int8(saved_model_dir, tflite_path, train_rows)

    print("Evaluating INT8 model on the test split...")
    tflite_eval, _ = evaluate_int8(tflite_path, test_rows, float_probabilities)

    print("Writing C header...")
    header_path = esp_dir / "waste_model_int8.h"
    write_c_header(tflite_payload, header_path)

    web_model_dir = MODELS_DIR / "web_model"
    web_size = (
        sum(path.stat().st_size for path in web_model_dir.iterdir() if path.is_file())
        if web_model_dir.exists()
        else None
    )

    export_info = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tensorflow": tf.__version__,
        "web_model": {
            "path": "models/web_model",
            "load_type": "tfjs_graph_model",
            "size_bytes": web_size,
            "input": {"shape": [1, IMG_SIZE, IMG_SIZE, 3], "dtype": "float32", "value_range": [0, 255]},
            "output": {"shape": [1, len(CLASSES)], "dtype": "float32", "class_order": CLASSES},
            "preprocessing": "Center-crop to square, resize 160x160, raw RGB 0-255; rescaling is inside the graph.",
        },
        "esp32_model": {
            "path": tflite_path.relative_to(ROOT).as_posix(),
            "header": header_path.relative_to(ROOT).as_posix(),
            "size_bytes": len(tflite_payload),
            "sha256": sha256_bytes(tflite_payload),
            "quantization": "full integer INT8 (weights, activations, input, output)",
            "input": tflite_eval["input"],
            "output": tflite_eval["output"],
            "test_accuracy": tflite_eval["int8_accuracy"],
            "prediction_agreement_with_float": tflite_eval["prediction_agreement"],
            "ops": tflite_eval["ops"]["unique"],
            "ops_outside_known_tflm_set": tflite_eval["ops"]["outside_known_tflm_set"],
            "target_board": "Freenove ESP32-S3 WROOM CAM (ESP32-S3-WROOM-1 N8R8, 8 MB flash, 8 MB PSRAM)",
            "target_board_flash_mb": 8,
            "target_board_psram_mb": 8,
            "verification_scope": (
                "Model conversion and PC-side INT8 evaluation complete. Deployment on the board "
                "was not executed in this project; flash/PSRAM fit must be confirmed on hardware."
            ),
        },
    }
    write_json(DATA_DIR / "export_info.json", export_info)

    esp_readme = f"""# ESP32-S3 deployment notes

Target board: **Freenove ESP32-S3 WROOM CAM** (ESP32-S3-WROOM-1 **N8R8**: 8 MB flash, 8 MB octal PSRAM).

## Files

- `waste_model_int8.tflite` - fully integer-quantized TFLite model, {len(tflite_payload) / 1e6:.2f} MB.
- `waste_model_int8.h` - the same bytes as a C++11 byte array (`waste_model_int8_tflite`, `waste_model_int8_tflite_len`).

## Input / output contract

- Input: `[1, {IMG_SIZE}, {IMG_SIZE}, 3]` int8, RGB, raw pixels 0-255.
  - quantization: scale `{tflite_eval['input']['scale']:.8f}`, zero point `{tflite_eval['input']['zero_point']}`.
  - Quantize with: `q = round(pixel / scale) + zero_point`, clipped to [-128, 127].
- Output: `[1, {len(CLASSES)}]` int8 probabilities in class order `{CLASSES}`.
  - dequantize with: `p = (q - ({tflite_eval['output']['zero_point']})) * {tflite_eval['output']['scale']:.8f}`.
- Preprocessing: capture RGB888, center-crop to a square, resize to {IMG_SIZE}x{IMG_SIZE}.
  Do not apply MobileNetV2 `preprocess_input` manually; rescaling is baked into the model.

## Measured on PC (not on the board)

- INT8 test accuracy: {tflite_eval['int8_accuracy']:.4f} on {len(test_rows)} held-out images.
- Agreement with the float model: {tflite_eval['prediction_agreement']:.4f}.
- Model file size: {len(tflite_payload) / 1e6:.2f} MB. With an 8 MB flash board this fits the
  application partition only if a partition table with enough app space is selected; the model
  plus ESP-IDF/Arduino app, camera driver and TFLM runtime must fit together.
- Known TFLM kernels used: {", ".join(tflite_eval['ops']['unique'])}.
- Ops outside the known TFLM kernel list: {", ".join(tflite_eval['ops']['outside_known_tflm_set']) or "none"}.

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
`{CLASSES}` and the same preprocessing.
"""
    (esp_dir / "README.md").write_text(esp_readme, encoding="utf-8")

    print("\nExport report")
    print(f"  TF.js model size: {(web_size or 0) / 1e6:.2f} MB" if web_size else "  TF.js model: skipped")
    print(f"  INT8 model size: {len(tflite_payload) / 1e6:.2f} MB")
    print(f"  INT8 test accuracy: {tflite_eval['int8_accuracy']:.4f} "
          f"(agreement with float {tflite_eval['prediction_agreement']:.4f})")
    print(f"  input: {tflite_eval['input']}")
    print(f"  output: {tflite_eval['output']}")
    print(f"  ops: {', '.join(tflite_eval['ops']['unique'])}")
    if tflite_eval["ops"]["outside_known_tflm_set"]:
        print(f"  WARNING unsupported-looking ops: {tflite_eval['ops']['outside_known_tflm_set']}")


if __name__ == "__main__":
    main()