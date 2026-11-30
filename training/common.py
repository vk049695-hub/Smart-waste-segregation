"""Shared constants and data helpers for the waste classification project.

Class order is part of the model contract: training, evaluation, TF.js and the
TFLite export all use CLASSES exactly in this order.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CLASSES = ["metal", "organic", "paper", "plastic"]
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASSES)}
DISPLAY_NAMES = {
    "metal": "Metal",
    "organic": "Organic",
    "paper": "Paper",
    "plastic": "Plastic",
}

IMG_SIZE = 160
SEED = 42
DEFAULT_THRESHOLD = 0.60

DATA_DIR = ROOT / "data"
MANIFEST_DIR = DATA_DIR / "manifests"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        # Seeding is best effort; data augmentation uses TF's seeded RNG.
        pass


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def read_json(path: Path, default=None):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return default


def load_image_array(path: Path, size: int = IMG_SIZE) -> np.ndarray:
    """Load an image as uint8 RGB, center-cropped to square and resized."""
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        left = (width - side) // 2
        top = (height - side) // 2
        image = image.crop((left, top, left + side, top + side))
        image = image.resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(image, dtype=np.uint8)


def _augment(image):
    import tensorflow as tf

    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=25.0)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    image = tf.image.random_saturation(image, lower=0.85, upper=1.15)
    image = tf.clip_by_value(image, 0.0, 255.0)

    scale = tf.random.uniform([], 0.85, 1.0)
    crop = tf.maximum(8, tf.cast(tf.round(IMG_SIZE * scale), tf.int32))
    offset_y = tf.random.uniform([], 0, IMG_SIZE - crop + 1, dtype=tf.int32)
    offset_x = tf.random.uniform([], 0, IMG_SIZE - crop + 1, dtype=tf.int32)
    image = tf.image.crop_to_bounding_box(image, offset_y, offset_x, crop, crop)
    image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE], antialias=True)
    return image


def build_tf_dataset(rows: list[dict], training: bool, batch_size: int = 32, seed: int = SEED):
    """Build a tf.data pipeline from manifest rows. Images stay in 0-255 float32;
    the model contains its own Rescaling layer, so TF.js and TFLite receive the
    same raw-pixel input contract."""
    import tensorflow as tf

    paths = [str(ROOT / row["path"]) for row in rows]
    labels = np.asarray([CLASS_TO_INDEX[row["label"]] for row in rows], dtype=np.int32)

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_jpeg(raw, channels=3)
        image = tf.image.resize(image, [IMG_SIZE, IMG_SIZE], antialias=True)
        image = tf.cast(image, tf.float32)
        return image, label

    dataset = dataset.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        # Cache decoded frames in RAM so later epochs skip JPEG decoding. The
        # cache holds resized float frames; shuffle happens after the cache.
        dataset = dataset.cache()
        dataset = dataset.shuffle(len(rows), seed=seed, reshuffle_each_iteration=True)
        dataset = dataset.map(
            lambda image, label: (_augment(image), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def build_model(alpha: float = 0.5, dropout: float = 0.25):
    """MobileNetV2 transfer-learning model sized for the ESP32-S3 camera.

    The Rescaling layer is inside the model so exported TF.js/TFLite models take
    raw 0-255 RGB pixels, matching the browser and ESP32 camera pipelines.
    """
    import tensorflow as tf
    from tensorflow import keras

    base = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        alpha=alpha,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    base_has_rescaling = any(
        isinstance(layer, keras.layers.Rescaling) for layer in base.layers[:4]
    )

    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = inputs
    if not base_has_rescaling:
        x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0, name="preprocess")(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = keras.layers.Dense(
        len(CLASSES), activation="softmax", dtype="float32", name="predictions"
    )(x)

    model = keras.Model(inputs, outputs, name="waste_mobilenetv2")
    return model, base


def class_weights_from_rows(rows: list[dict]) -> dict[int, float]:
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    for row in rows:
        counts[CLASS_TO_INDEX[row["label"]]] += 1
    total = counts.sum()
    present = counts > 0
    weights = np.ones(len(CLASSES), dtype=np.float64)
    weights[present] = total / (present.sum() * counts[present])
    weights = np.clip(weights, 0.25, 5.0)
    return {index: float(weight) for index, weight in enumerate(weights)}