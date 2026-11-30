"""Phase 2: train the edge-friendly MobileNetV2 waste classifier.

Two stages:
  1. Train a new classification head with the ImageNet backbone frozen.
  2. Fine-tune the backbone at a low learning rate (BatchNorm frozen).

Run:  .venv/Scripts/python.exe training/train.py
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES,
    IMG_SIZE,
    MANIFEST_DIR,
    MODELS_DIR,
    RESULTS_DIR,
    SEED,
    build_model,
    build_tf_dataset,
    class_weights_from_rows,
    read_manifest,
    set_seed,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-epochs", type=int, default=10)
    parser.add_argument("--stage2-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--finetune-learning-rate", type=float, default=2e-5)
    return parser.parse_args()


def plot_history(history_payload: dict, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = ["stage1", "stage2"]
    colors = {"accuracy": "#0f766e", "val_accuracy": "#0ea5e9"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for axis, metric in zip(axes, ["accuracy", "loss"]):
        offset = 0
        for stage in stages:
            history = history_payload.get(stage, {})
            if not history:
                continue
            epochs = range(offset + 1, offset + 1 + len(history[metric]))
            axis.plot(epochs, history[metric], color=colors.get(metric, "#0f766e"),
                      linestyle="--", marker="o", markersize=3, label=f"train {stage}")
            axis.plot(epochs, history[f"val_{metric}"], color=colors.get(f"val_{metric}", "#0ea5e9"),
                      linestyle="-", marker="s", markersize=3, label=f"val {stage}")
            axis.axvline(offset + 0.5, color="#94a3b8", linewidth=0.8)
            offset += len(history[metric])
        axis.set_title(metric.capitalize())
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    fig.suptitle("Waste classifier training history")
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    import tensorflow as tf
    from tensorflow import keras

    print(f"TensorFlow {tf.__version__} | Keras {keras.__version__}")
    set_seed(SEED)

    train_rows = read_manifest(MANIFEST_DIR / "train.csv")
    val_rows = read_manifest(MANIFEST_DIR / "val.csv")
    test_rows = read_manifest(MANIFEST_DIR / "test.csv")
    if not train_rows or not val_rows or not test_rows:
        raise SystemExit("Manifests are empty. Run training/preprocess.py first.")

    print(f"Images -> train {len(train_rows)}, val {len(val_rows)}, test {len(test_rows)}")
    class_weights = class_weights_from_rows(train_rows)
    print("Class weights:", {CLASSES[key]: round(value, 3) for key, value in class_weights.items()})

    train_ds = build_tf_dataset(train_rows, training=True, batch_size=args.batch_size)
    val_ds = build_tf_dataset(val_rows, training=False, batch_size=args.batch_size)

    model, base = build_model(alpha=args.alpha, dropout=args.dropout)
    model.summary(expand_nested=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = MODELS_DIR / "best_model.keras"
    if best_path.exists():
        best_path.unlink()

    csv_stage1 = RESULTS_DIR / "training_stage1.csv"
    csv_stage2 = RESULTS_DIR / "training_stage2.csv"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy"),
        ],
    )

    stage1_callbacks = [
        keras.callbacks.ModelCheckpoint(
            best_path, monitor="val_accuracy", save_best_only=True, mode="max", verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
        ),
        keras.callbacks.CSVLogger(csv_stage1, append=False),
    ]

    print("\n=== Stage 1: training the classification head ===")
    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage1_epochs,
        class_weight=class_weights,
        callbacks=stage1_callbacks,
        verbose=2,
    )
    best_stage1_val_acc = max(history1.history["val_accuracy"])
    best_stage1_val_loss = min(history1.history["val_loss"])
    print(f"Stage 1 best val_accuracy={best_stage1_val_acc:.4f}, val_loss={best_stage1_val_loss:.4f}")

    stage1_weights_path = MODELS_DIR / "_stage1_best.keras"
    model.save(stage1_weights_path)
    model = keras.models.load_model(stage1_weights_path, compile=False)

    print("\n=== Stage 2: fine-tuning the backbone ===")
    base = next(layer for layer in model.layers if layer.name.startswith("mobilenetv2"))
    base.trainable = True
    for layer in base.layers:
        if isinstance(layer, keras.layers.BatchNormalization):
            layer.trainable = False
    trainable_count = sum(int(tf.size(w)) for w in model.trainable_weights)
    print(f"Trainable parameters after unfreeze: {trainable_count:,}")

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.finetune_learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy"),
        ],
    )

    stage2_callbacks = [
        keras.callbacks.ModelCheckpoint(
            best_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            initial_value_threshold=best_stage1_val_acc,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
        ),
        keras.callbacks.CSVLogger(csv_stage2, append=False),
    ]

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.stage2_epochs,
        class_weight=class_weights,
        callbacks=stage2_callbacks,
        verbose=2,
    )

    best_model = keras.models.load_model(best_path, compile=False)
    best_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.finetune_learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_accuracy"),
        ],
    )
    best_model.save(MODELS_DIR / "final_model.keras")

    history_payload = {
        "stage1": {key: [float(value) for value in values] for key, values in history1.history.items()},
        "stage2": {key: [float(value) for value in values] for key, values in history2.history.items()},
    }
    write_json(RESULTS_DIR / "training_history.json", history_payload)
    plot_history(history_payload, RESULTS_DIR / "training_history.png")

    loss, accuracy, top2 = best_model.evaluate(
        build_tf_dataset(train_rows, training=False, batch_size=args.batch_size), verbose=0
    )
    val_loss, val_accuracy, val_top2 = best_model.evaluate(val_ds, verbose=0)

    model_hash = hashlib.sha256(best_path.read_bytes()).hexdigest()
    config = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "architecture": f"MobileNetV2 alpha={args.alpha} + GAP + dropout + dense(4, softmax)",
        "input_size": IMG_SIZE,
        "classes": CLASSES,
        "seed": SEED,
        "hyperparameters": {
            "stage1_epochs_requested": args.stage1_epochs,
            "stage1_epochs_run": len(history1.history["loss"]),
            "stage2_epochs_requested": args.stage2_epochs,
            "stage2_epochs_run": len(history2.history["loss"]),
            "batch_size": args.batch_size,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "finetune_learning_rate": args.finetune_learning_rate,
            "class_weight": {CLASSES[key]: round(value, 4) for key, value in class_weights.items()},
        },
        "data": {
            "train": len(train_rows),
            "val": len(val_rows),
            "test": len(test_rows),
        },
        "best_model": {
            "path": best_path.relative_to(MODELS_DIR.parent).as_posix(),
            "sha256": model_hash,
            "size_bytes": best_path.stat().st_size,
        },
        "metrics_on_training_set": {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "top2_accuracy": float(top2),
        },
        "metrics_on_validation_set": {
            "loss": float(val_loss),
            "accuracy": float(val_accuracy),
            "top2_accuracy": float(val_top2),
        },
        "stage1_best_val_accuracy": float(best_stage1_val_acc),
        "note": "Test-set metrics are produced only by training/evaluate.py on unseen images.",
    }
    write_json(RESULTS_DIR / "training_config.json", config)
    write_json(
        RESULTS_DIR / "training_summary.json",
        {
            "best_val_accuracy": max(history1.history["val_accuracy"] + history2.history["val_accuracy"]),
            "stage1_epochs": len(history1.history["loss"]),
            "stage2_epochs": len(history2.history["loss"]),
            "train_accuracy": float(accuracy),
            "val_accuracy": float(val_accuracy),
        },
    )

    print("\nTraining finished.")
    print(f"  best model: {best_path} ({best_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  train accuracy: {accuracy:.4f} | val accuracy: {val_accuracy:.4f}")
    print("  Next: python training/evaluate.py (unseen test set)")


if __name__ == "__main__":
    main()