"""Phase 2 evaluation: measure the trained model on the untouched test split.

Produces accuracy, precision/recall/F1, confusion matrix, per-class and
per-source results, a confidence-threshold table and sample predictions.

Run:  .venv/Scripts/python.exe training/evaluate.py
"""
from __future__ import annotations

import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES,
    DEFAULT_THRESHOLD,
    DISPLAY_NAMES,
    IMG_SIZE,
    MANIFEST_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    build_tf_dataset,
    read_json,
    read_manifest,
    write_json,
)

THRESHOLDS = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]


def plot_confusion(counts: np.ndarray, normalized: np.ndarray, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    for axis, matrix, title, fmt in (
        (axes[0], counts, "Confusion matrix (counts)", "d"),
        (axes[1], normalized, "Confusion matrix (row-normalized)", ".2f"),
    ):
        image = axis.imshow(matrix, cmap="YlGnBu", vmin=0, vmax=matrix.max() if matrix.max() else 1)
        axis.set_xticks(range(len(CLASSES)))
        axis.set_yticks(range(len(CLASSES)))
        axis.set_xticklabels([DISPLAY_NAMES[c] for c in CLASSES])
        axis.set_yticklabels([DISPLAY_NAMES[c] for c in CLASSES])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        axis.set_title(title)
        for row in range(len(CLASSES)):
            for column in range(len(CLASSES)):
                value = matrix[row, column]
                axis.text(
                    column,
                    row,
                    format(value, fmt),
                    ha="center",
                    va="center",
                    color="white" if value > matrix.max() * 0.6 else "black",
                    fontsize=10,
                )
        fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def save_prediction_samples(rows, probabilities, predicted, output: Path) -> list[dict]:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    rng = random.Random(SEED)
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    bold_path = Path("C:/Windows/Fonts/arialbd.ttf")
    font = ImageFont.truetype(str(font_path), 15) if font_path.exists() else ImageFont.load_default()
    bold = ImageFont.truetype(str(bold_path), 16) if bold_path.exists() else font

    indices_by_label = {label: [] for label in CLASSES}
    for index, row in enumerate(rows):
        indices_by_label[row["label"]].append(index)
    chosen: list[int] = []
    for label in CLASSES:
        candidates = indices_by_label[label]
        chosen.extend(rng.sample(candidates, min(3, len(candidates))))

    from common import ROOT

    tile, padding, caption_height = 210, 12, 58
    columns = 3
    rows_count = (len(chosen) + columns - 1) // columns
    canvas = Image.new(
        "RGB",
        (columns * tile + padding * 2, rows_count * (tile + caption_height) + padding + 40),
        (248, 250, 252),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((padding, 10), "Test-set prediction samples (red = incorrect)", fill=(15, 23, 42), font=bold)

    payload = []
    for position, index in enumerate(chosen):
        row = rows[index]
        true_label = row["label"]
        pred_label = CLASSES[int(predicted[index])]
        confidence = float(probabilities[index].max())
        correct = pred_label == true_label
        with Image.open(ROOT / row["path"]) as image:
            thumb = ImageOps.exif_transpose(image).convert("RGB").resize((tile - 8, tile - 8))
        x = padding + (position % columns) * tile
        y = 40 + (position // columns) * (tile + caption_height)
        canvas.paste(thumb, (x, y))
        draw.rectangle(
            [x - 2, y - 2, x + tile - 6, y + tile - 6],
            outline=(22, 163, 74) if correct else (220, 38, 38),
            width=4 if not correct else 2,
        )
        draw.text((x + 2, y + tile + 2), f"Actual: {DISPLAY_NAMES[true_label]}", fill=(15, 23, 42), font=font)
        draw.text(
            (x + 2, y + tile + 20),
            f"Predicted: {DISPLAY_NAMES[pred_label]} ({confidence:.1%})",
            fill=(22, 101, 52) if correct else (185, 28, 28),
            font=font,
        )
        payload.append(
            {
                "path": row["path"],
                "source": row["source"],
                "actual": true_label,
                "predicted": pred_label,
                "confidence": round(confidence, 4),
                "correct": correct,
                "probabilities": {
                    CLASSES[i]: round(float(probabilities[index][i]), 4) for i in range(len(CLASSES))
                },
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    return payload


def main() -> None:
    import tensorflow as tf
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_rows = read_manifest(MANIFEST_DIR / "test.csv")
    if not test_rows:
        raise SystemExit("Test manifest missing. Run training/preprocess.py first.")

    model_path = MODELS_DIR / "best_model.keras"
    if not model_path.exists():
        raise SystemExit("models/best_model.keras not found. Run training/train.py first.")

    model = tf.keras.models.load_model(model_path, compile=False)
    dataset = build_tf_dataset(test_rows, training=False, batch_size=64)
    probabilities = model.predict(dataset, verbose=1)
    if probabilities.shape[1] != len(CLASSES):
        raise SystemExit(f"Unexpected output shape {probabilities.shape}")

    labels = np.asarray([CLASSES.index(row["label"]) for row in test_rows], dtype=np.int32)
    predicted = probabilities.argmax(axis=1)
    accuracy = float(accuracy_score(labels, predicted))

    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=list(range(len(CLASSES))), zero_division=0
    )
    macro = precision_recall_fscore_support(
        labels, predicted, labels=list(range(len(CLASSES))), average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        labels, predicted, labels=list(range(len(CLASSES))), average="weighted", zero_division=0
    )
    counts = confusion_matrix(labels, predicted, labels=list(range(len(CLASSES))))
    normalized = counts.astype(np.float64) / np.maximum(counts.sum(axis=1, keepdims=True), 1)

    top2_correct = sum(
        1 for index, label in enumerate(labels) if label in np.argsort(probabilities[index])[-2:]
    )
    top2_accuracy = top2_correct / len(labels)

    per_class = {}
    for index, label in enumerate(CLASSES):
        per_class[label] = {
            "display_name": DISPLAY_NAMES[label],
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }

    per_source = {}
    for source in sorted({row["source"] for row in test_rows}):
        indices = [index for index, row in enumerate(test_rows) if row["source"] == source]
        source_labels = labels[indices]
        source_predicted = predicted[indices]
        source_probs = probabilities[indices]
        per_source[source] = {
            "images": len(indices),
            "accuracy": float(accuracy_score(source_labels, source_predicted)),
            "mean_confidence": float(source_probs.max(axis=1).mean()),
            "per_class_support": {
                CLASSES[label]: int((source_labels == label).sum()) for label in range(len(CLASSES))
            },
        }

    threshold_table = []
    for threshold in THRESHOLDS:
        confident = probabilities.max(axis=1) >= threshold
        coverage = float(confident.mean())
        if confident.any():
            confident_accuracy = float((predicted[confident] == labels[confident]).mean())
            confident_count = int(confident.sum())
        else:
            confident_accuracy = None
            confident_count = 0
        threshold_table.append(
            {
                "threshold": threshold,
                "coverage": coverage,
                "confident_predictions": confident_count,
                "uncertain_predictions": int(len(labels) - confident_count),
                "accuracy_on_confident": confident_accuracy,
            }
        )

    plot_confusion(counts, normalized.astype(np.float64), RESULTS_DIR / "confusion_matrix.png")
    sample_predictions = save_prediction_samples(
        test_rows, probabilities, predicted, RESULTS_DIR / "sample_predictions.png"
    )

    report_lines = [
        "Waste classification - independent test set",
        f"Model: {model_path.name}",
        f"Test images: {len(test_rows)}",
        f"Accuracy: {accuracy:.4f}",
        f"Macro precision/recall/F1: {macro[0]:.4f} / {macro[1]:.4f} / {macro[2]:.4f}",
        f"Weighted precision/recall/F1: {weighted[0]:.4f} / {weighted[1]:.4f} / {weighted[2]:.4f}",
        f"Top-2 accuracy: {top2_accuracy:.4f}",
        "",
        "Per class:",
    ]
    for label in CLASSES:
        row = per_class[label]
        report_lines.append(
            f"  {DISPLAY_NAMES[label]:8s} precision {row['precision']:.4f}  recall {row['recall']:.4f}  "
            f"f1 {row['f1']:.4f}  support {row['support']}"
        )
    report_lines += ["", "Confusion matrix rows=true, columns=predicted:"]
    report_lines.append("        " + "  ".join(f"{DISPLAY_NAMES[c]:>8s}" for c in CLASSES))
    for index, label in enumerate(CLASSES):
        report_lines.append(
            f"{DISPLAY_NAMES[label]:>8s}  " + "  ".join(f"{value:8d}" for value in counts[index])
        )
    report_lines += ["", "Per source:"]
    for source, payload in per_source.items():
        report_lines.append(
            f"  {source}: accuracy {payload['accuracy']:.4f} on {payload['images']} images"
        )
    (RESULTS_DIR / "classification_report.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    training_config = read_json(RESULTS_DIR / "training_config.json", {})
    training_summary = read_json(RESULTS_DIR / "training_summary.json", {})
    dataset_summary = read_json(Path("data/dataset_summary.json"), {})
    if not dataset_summary:
        from common import DATA_DIR

        dataset_summary = read_json(DATA_DIR / "dataset_summary.json", {})

    metrics = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "model_path": f"models/{model_path.name}",
        "model_size_bytes": model_path.stat().st_size,
        "test_images": len(test_rows),
        "accuracy": accuracy,
        "top2_accuracy": top2_accuracy,
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": per_class,
        "per_source": per_source,
        "confusion_matrix": {
            "labels": CLASSES,
            "display_names": [DISPLAY_NAMES[c] for c in CLASSES],
            "counts": counts.tolist(),
            "normalized": np.round(normalized, 4).tolist(),
        },
        "confidence_threshold": DEFAULT_THRESHOLD,
        "threshold_table": threshold_table,
        "training": {
            "train_accuracy": training_config.get("metrics_on_training_set", {}).get("accuracy"),
            "validation_accuracy": training_config.get("metrics_on_validation_set", {}).get("accuracy"),
            "best_val_accuracy": training_summary.get("best_val_accuracy"),
        },
        "test_set": {
            "train": dataset_summary.get("totals", {}).get("train"),
            "val": dataset_summary.get("totals", {}).get("val"),
            "test": dataset_summary.get("totals", {}).get("test"),
        },
        "sample_predictions": sample_predictions,
    }
    write_json(RESULTS_DIR / "evaluation.json", metrics)

    model_info = {
        "model_name": "MobileNetV2 (alpha 0.5) transfer learning",
        "classes": CLASSES,
        "display_names": DISPLAY_NAMES,
        "input_size": IMG_SIZE,
        "preprocessing": "RGB, center-crop to square, resize to 160x160, raw 0-255; Rescaling(1/127.5,-1) is inside the model",
        "confidence_threshold": DEFAULT_THRESHOLD,
        "trained_at": training_config.get("trained_at"),
        "evaluated_at": metrics["evaluated_at"],
        "model_size_bytes": metrics["model_size_bytes"],
        "test_metrics": {
            "accuracy": accuracy,
            "top2_accuracy": top2_accuracy,
            "macro_precision": float(macro[0]),
            "macro_recall": float(macro[1]),
            "macro_f1": float(macro[2]),
            "weighted_f1": float(weighted[2]),
            "test_images": len(test_rows),
        },
        "per_class": per_class,
        "per_source": per_source,
        "confusion_matrix": metrics["confusion_matrix"],
        "threshold_table": threshold_table,
        "training": metrics["training"],
        "test_set": metrics["test_set"],
        "dataset": {
            "totals": dataset_summary.get("totals", {}),
            "per_class": dataset_summary.get("per_class", {}),
            "sources": dataset_summary.get("sources", {}),
            "image_sizes": dataset_summary.get("image_sizes", {}),
        },
        "artifacts": {
            "confusion_matrix": "/results/confusion_matrix.png",
            "training_history": "/results/training_history.png",
            "sample_predictions": "/results/sample_predictions.png",
            "dataset_samples": "/results/dataset_samples.png",
            "classification_report": "/results/classification_report.txt",
        },
        "note": "All metrics are measured on the held-out test split created by training/preprocess.py.",
    }
    from common import DATA_DIR

    write_json(DATA_DIR / "model_info.json", model_info)

    print("\nTest evaluation (independent split)")
    print(f"  accuracy: {accuracy:.4f}")
    print(f"  macro F1: {macro[2]:.4f} | weighted F1: {weighted[2]:.4f}")
    for label in CLASSES:
        row = per_class[label]
        print(f"  {DISPLAY_NAMES[label]:8s} precision {row['precision']:.3f}  recall {row['recall']:.3f}  "
              f"f1 {row['f1']:.3f}  support {row['support']}")
    print(f"  artifacts: {RESULTS_DIR.relative_to(MODELS_DIR.parent)}")


if __name__ == "__main__":
    main()