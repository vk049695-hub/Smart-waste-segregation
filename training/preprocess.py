"""Phase 1: inspect both datasets, validate images, and build leakage-safe splits.

Nothing in the source dataset folders is modified or deleted. Every exclusion is
written to data/dataset_summary.json with a reason.

Run:  .venv/Scripts/python.exe training/preprocess.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    CLASSES,
    DATA_DIR,
    DISPLAY_NAMES,
    MANIFEST_DIR,
    RESULTS_DIR,
    ROOT,
    SEED,
    write_json,
)

EDGE_DIR = ROOT / "Dataset" / "1"
REALWASTE_DIR = ROOT / "Dataset" / "realwaste-main" / "RealWaste"
REALWASTE_LABELS = {
    "Metal": "metal",
    "Paper": "paper",
    "Plastic": "plastic",
    "Food Organics": "organic",
}
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
NEAR_DUP_MAX_DISTANCE = 4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_hex(image: Image.Image) -> str:
    gray = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016X}"


def image_stats(rgb: Image.Image) -> tuple[float, float]:
    thumb = rgb.resize((128, 128), Image.Resampling.BILINEAR)
    gray = np.asarray(thumb.convert("L"), dtype=np.float32)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var()), float(gray.mean())


def normalize_label(raw) -> tuple[str, list[str]]:
    """Edge Impulse concatenates per-box labels for multi-object images
    (e.g. 'organic, organic'). Normalize to a single class only when every
    entry is the same class; never invent a label when classes disagree."""
    parts = [part.strip().lower() for part in str(raw or "").split(",") if part.strip()]
    unique = list(dict.fromkeys(parts))
    if len(unique) == 1 and unique[0] in CLASSES:
        return unique[0], unique
    return "", unique


def parse_yolo_labels(path: Path, issues: list[str]) -> tuple[int, list[int]]:
    class_ids: list[int] = []
    if not path.exists():
        issues.append("missing_yolo_label_file")
        return 0, class_ids
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            issues.append(f"malformed_yolo_line_{line_number}")
            continue
        try:
            class_id = int(float(parts[0]))
            cx, cy, width, height = (float(value) for value in parts[1:])
        except ValueError:
            issues.append(f"non_numeric_yolo_line_{line_number}")
            continue
        if not 0 <= class_id < len(CLASSES):
            issues.append(f"yolo_class_id_out_of_range_{class_id}")
            continue
        if not all(-1e-6 <= value <= 1.0 + 1e-6 for value in (cx, cy, width, height)):
            issues.append(f"yolo_bbox_out_of_bounds_line_{line_number}")
        if width <= 0 or height <= 0:
            issues.append(f"yolo_bbox_zero_area_line_{line_number}")
        class_ids.append(class_id)
    return len(class_ids), class_ids


def collect_records() -> tuple[list[dict], dict]:
    records: list[dict] = []
    report = {
        "edge_impulse": {"scanned": 0, "excluded": 0},
        "realwaste": {"scanned": 0, "excluded": 0},
        "stray_files": [],
    }

    metadata_dir = EDGE_DIR / "metadata"
    labels_dir = EDGE_DIR / "labels"
    for image_path in sorted((EDGE_DIR / "images").glob("*.jpg")):
        report["edge_impulse"]["scanned"] += 1
        issues: list[str] = []
        metadata_path = metadata_dir / f"{image_path.name}.json"
        metadata = {}
        if not metadata_path.exists():
            issues.append("missing_metadata")
        else:
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                issues.append("invalid_metadata_json")

        metadata_label, metadata_parts = normalize_label(metadata.get("label", ""))
        raw_metadata_label = str(metadata.get("label", "")).strip().lower()
        if not metadata_label:
            if len(set(metadata_parts)) > 1:
                issues.append("metadata_label_multiple_distinct_classes")
            elif raw_metadata_label:
                issues.append(f"unknown_metadata_label_{raw_metadata_label}")
        elif raw_metadata_label != metadata_label:
            report["edge_impulse"]["label_normalized_multibox"] = (
                report["edge_impulse"].get("label_normalized_multibox", 0) + 1
            )

        filename_token, _ = normalize_label(image_path.name.rsplit(".", 2)[-2])
        if metadata_label and filename_token and filename_token != metadata_label:
            issues.append(f"filename_label_mismatch_{filename_token}_vs_{metadata_label}")

        bbox_count, bbox_class_ids = parse_yolo_labels(
            labels_dir / f"{image_path.stem}.txt", issues
        )
        if bbox_class_ids:
            bbox_labels = {CLASSES[class_id] for class_id in bbox_class_ids}
            if metadata_label in CLASSES and bbox_labels != {metadata_label}:
                issues.append(f"bbox_label_mismatch_{sorted(bbox_labels)}")
        metadata_boxes = metadata.get("boundingBoxes") or []
        if metadata and len(metadata_boxes) != bbox_count:
            issues.append(f"bbox_count_mismatch_meta_{len(metadata_boxes)}_yolo_{bbox_count}")

        record = {
            "path": image_path.relative_to(ROOT).as_posix(),
            "label": metadata_label if metadata_label in CLASSES else "",
            "source": "edge_impulse",
            "origin_group": "edge_impulse_testing_split",
            "bbox_count": bbox_count,
        }
        finalize_record(record, image_path, issues, report, "edge_impulse")
        if record.get("valid"):
            records.append(record)

    for folder, label in sorted(REALWASTE_LABELS.items()):
        folder_path = REALWASTE_DIR / folder
        if not folder_path.is_dir():
            report["realwaste"][f"missing_folder_{folder}"] = True
            continue
        for image_path in sorted(folder_path.glob("*.jpg")):
            report["realwaste"]["scanned"] += 1
            record = {
                "path": image_path.relative_to(ROOT).as_posix(),
                "label": label,
                "source": "realwaste",
                "origin_group": f"realwaste_{folder}",
                "bbox_count": 0,
            }
            finalize_record(record, image_path, [], report, "realwaste")
            if record.get("valid"):
                records.append(record)

    for directory in (EDGE_DIR, REALWASTE_DIR):
        for path in directory.rglob("*"):
            if path.is_file() and path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                if directory == EDGE_DIR and path.parent.name in {"labels", "metadata"}:
                    continue
                if directory == EDGE_DIR and path.name in {"README.txt", "classes.txt", "samples_listing.json"}:
                    continue
                if directory == REALWASTE_DIR and path.suffix.lower() == ".md":
                    continue
                report["stray_files"].append(path.relative_to(ROOT).as_posix())

    return records, report


def finalize_record(record: dict, image_path: Path, issues: list[str], report: dict, key: str) -> None:
    if not record["label"]:
        issues.append("no_valid_label")
    try:
        if image_path.stat().st_size == 0:
            raise ValueError("zero_byte_file")
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image)
            rgb = image.convert("RGB")
            width, height = rgb.size
            sharpness, brightness = image_stats(rgb)
            record["dhash"] = dhash_hex(rgb)
        if width < 64 or height < 64:
            issues.append(f"low_resolution_{width}x{height}")
    except Exception as error:  # unreadable image -> exclude with reason
        record["valid"] = False
        record["exclusion_reason"] = f"unreadable_image: {type(error).__name__}: {error}"
        record["issues"] = issues
        report[key]["excluded"] += 1
        report.setdefault("excluded", []).append(
            {"path": record["path"], "reason": record["exclusion_reason"]}
        )
        return

    if any(issue.startswith("no_valid_label") or issue.startswith("unknown_metadata_label") for issue in issues):
        record["valid"] = False
        record["exclusion_reason"] = "invalid_or_unknown_label"
        record["issues"] = issues
        report[key]["excluded"] += 1
        report.setdefault("excluded", []).append(
            {"path": record["path"], "reason": record["exclusion_reason"], "issues": issues}
        )
        return

    record.update(
        {
            "valid": True,
            "width": width,
            "height": height,
            "sharpness": round(sharpness, 2),
            "brightness": round(brightness, 2),
            "sha256": sha256_file(image_path),
            "issues": issues,
        }
    )
    report.setdefault("_all_issues", []).append({"path": record["path"], "issues": issues})


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def popcount_array(values: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    raw = values.view(np.uint8).reshape(-1, 8)
    return np.unpackbits(raw, axis=1).sum(axis=1).reshape(values.shape)


def duplicate_groups(records: list[dict]) -> dict:
    union = UnionFind(len(records))
    sha_map: dict[str, int] = {}
    for index, record in enumerate(records):
        previous = sha_map.setdefault(record["sha256"], index)
        if previous != index:
            union.union(previous, index)

    hashes = np.asarray([int(record["dhash"], 16) for record in records], dtype=np.uint64)
    near_pairs = 0
    examples = []
    for index in range(len(records)):
        distances = popcount_array(np.bitwise_xor(hashes[index], hashes))
        close = np.where(distances <= NEAR_DUP_MAX_DISTANCE)[0]
        close = close[close > index]
        for other in close:
            union.union(index, int(other))
            near_pairs += 1
            if len(examples) < 20:
                examples.append(
                    {
                        "left": records[index]["path"],
                        "right": records[other]["path"],
                        "hamming_distance": int(distances[other]),
                    }
                )

    groups: dict[int, list[int]] = defaultdict(list)
    for index in range(len(records)):
        groups[union.find(index)].append(index)
    for record_index, record in enumerate(records):
        record["group"] = f"g{union.find(record_index):05d}"

    multi = [members for members in groups.values() if len(members) > 1]
    exact_groups = defaultdict(list)
    for index, record in enumerate(records):
        exact_groups[record["sha256"]].append(index)
    exact_multi = [members for members in exact_groups.values() if len(members) > 1]

    group_report = []
    for members in sorted(multi, key=len, reverse=True)[:50]:
        group_report.append(
            {
                "size": len(members),
                "labels": sorted({records[i]["label"] for i in members}),
                "sources": sorted({records[i]["source"] for i in members}),
                "members": [records[i]["path"] for i in members[:10]],
            }
        )

    return {
        "exact_duplicate_groups": len(exact_multi),
        "exact_duplicate_images": sum(len(members) for members in exact_multi),
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_groups": len(multi),
        "images_in_duplicate_groups": sum(len(members) for members in multi),
        "example_pairs": examples,
        "largest_groups": group_report,
    }


def assign_splits(records: list[dict]) -> list[str]:
    rng = random.Random(SEED)
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[record["group"]].append(index)

    buckets: dict[tuple[str, str], list[str]] = defaultdict(list)
    mixed_groups: list[str] = []
    for group_id, members in groups.items():
        labels = {records[i]["label"] for i in members}
        sources = {records[i]["source"] for i in members}
        if len(labels) == 1 and len(sources) == 1:
            buckets[(next(iter(labels)), next(iter(sources)))].append(group_id)
        else:
            # A near-duplicate group spanning labels/sources is kept together in
            # train only; this is conservative and avoids any leakage.
            mixed_groups.append(group_id)
            buckets[(records[members[0]]["label"], "_mixed")].append(group_id)

    split_of_group: dict[str, str] = {}
    for (_, _source), group_ids in buckets.items():
        rng.shuffle(group_ids)
        group_ids.sort(key=lambda gid: -len(groups[gid]))
        total = sum(len(groups[gid]) for gid in group_ids)
        targets = {split: total * ratio for split, ratio in SPLIT_RATIOS.items()}
        assigned = {split: 0 for split in SPLIT_RATIOS}
        for group_id in group_ids:
            if group_id in mixed_groups:
                chosen = "train"
            else:
                deficits = {s: targets[s] - assigned[s] for s in SPLIT_RATIOS}
                chosen = max(deficits, key=deficits.get)
            split_of_group[group_id] = chosen
            assigned[chosen] += len(groups[group_id])

    splits = [""] * len(records)
    for group_id, members in groups.items():
        for index in members:
            splits[index] = split_of_group[group_id]

    # Repair: guarantee every label occurs in val and test when enough groups exist.
    for label in CLASSES:
        for split in ("val", "test"):
            if not any(splits[i] == split and records[i]["label"] == label for i in range(len(records))):
                candidates = [
                    i
                    for i in range(len(records))
                    if records[i]["label"] == label and splits[i] == "train"
                ]
                if len(candidates) > 1:
                    chosen = min(candidates, key=lambda i: len(groups[records[i]["group"]]))
                    for index in groups[records[chosen]["group"]]:
                        splits[index] = split
    return splits


def hamming_check(records: list[dict], splits: list[str]) -> dict:
    by_group: dict[str, set[str]] = defaultdict(set)
    for record, split in zip(records, splits):
        by_group[record["group"]].add(split)
    leaking = {group: sorted(values) for group, values in by_group.items() if len(values) > 1}
    return {"groups_spanning_splits": len(leaking), "examples": dict(list(leaking.items())[:10])}


def load_font(size: int, bold: bool = False):
    candidates = [
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def save_sample_montage(records: list[dict], output: Path, per_class: int = 6, tile: int = 190) -> None:
    rng = random.Random(SEED)
    label_font = load_font(17, bold=True)
    caption_font = load_font(14)
    rows = len(CLASSES)
    width = per_class * tile + 130
    height = rows * (tile + 26) + 50
    canvas = Image.new("RGB", (width, height), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), "Dataset samples by category", fill=(15, 23, 42), font=load_font(22, bold=True))

    for row, label in enumerate(CLASSES):
        available = [record for record in records if record["label"] == label]
        chosen = rng.sample(available, min(per_class, len(available)))
        y = 50 + row * (tile + 26)
        draw.text((16, y + tile // 2 - 10), DISPLAY_NAMES[label], fill=(6, 95, 70), font=label_font)
        for column, record in enumerate(chosen):
            with Image.open(ROOT / record["path"]) as image:
                thumb = ImageOps.exif_transpose(image).convert("RGB").resize((tile - 8, tile - 8))
            x = 130 + column * tile
            canvas.paste(thumb, (x, y))
            caption = record["source"].replace("_", " ")
            draw.text((x + 2, y + tile - 6), caption, fill=(71, 85, 105), font=caption_font)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    print(f"  sample montage: {output.relative_to(ROOT)}")


def save_bbox_examples(records: list[dict], output: Path, per_class: int = 2, tile: int = 260) -> None:
    rng = random.Random(SEED + 1)
    edge_records = [record for record in records if record["source"] == "edge_impulse" and record["bbox_count"] > 0]
    if not edge_records:
        return
    draw_font = load_font(15, bold=True)
    canvas = Image.new("RGB", (per_class * tile * 2 + 24, len(CLASSES) * tile + 52), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 14), "Edge Impulse bounding-box annotations", fill=(15, 23, 42), font=load_font(22, bold=True))
    for row, label in enumerate(CLASSES):
        available = [record for record in edge_records if record["label"] == label]
        chosen = rng.sample(available, min(per_class, len(available)))
        for column, record in enumerate(chosen):
            path = ROOT / record["path"]
            label_path = EDGE_DIR / "labels" / f"{path.stem}.txt"
            with Image.open(path) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                width, height = rgb.size
                rgb = rgb.resize((tile - 8, tile - 8))
            tile_draw = ImageDraw.Draw(rgb)
            if label_path.exists():
                for line in label_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) != 5:
                        continue
                    cx, cy, bw, bh = (float(value) for value in parts[1:])
                    x1 = (cx - bw / 2) * (tile - 8)
                    y1 = (cy - bh / 2) * (tile - 8)
                    x2 = (cx + bw / 2) * (tile - 8)
                    y2 = (cy + bh / 2) * (tile - 8)
                    tile_draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=3)
            x = 12 + column * tile
            y = 52 + row * tile
            canvas.paste(rgb, (x, y))
            tile_draw = ImageDraw.Draw(canvas)
            tile_draw.text((x + 4, y + tile - 28), DISPLAY_NAMES[label], fill=(185, 28, 28), font=draw_font)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=92)
    print(f"  annotation examples: {output.relative_to(ROOT)}")


def main() -> None:
    print("Scanning dataset folders (read-only)...")
    records, scan_report = collect_records()
    all_issues = scan_report.pop("_all_issues", [])
    print(f"  valid images: {len(records)}")

    print("Checking exact and perceptual duplicates...")
    dup_report = duplicate_groups(records)
    print(
        f"  exact duplicate groups: {dup_report['exact_duplicate_groups']}, "
        f"near-duplicate pairs: {dup_report['near_duplicate_pairs']}"
    )

    splits = assign_splits(records)
    leakage = hamming_check(records, splits)
    if leakage["groups_spanning_splits"]:
        raise RuntimeError(f"Split leakage detected: {leakage}")

    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    fields = [
        "path",
        "label",
        "source",
        "split",
        "group",
        "width",
        "height",
        "bbox_count",
        "sharpness",
        "brightness",
        "sha256",
        "dhash",
        "issues",
    ]
    with open(MANIFEST_DIR / "all_images.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record, split in zip(records, splits):
            writer.writerow({**record, "split": split, "issues": ";".join(record.get("issues", []))})

    split_rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for record, split in zip(records, splits):
        split_rows[split].append(record)
        record["split"] = split

    for split, rows in split_rows.items():
        with open(MANIFEST_DIR / f"{split}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "issues": ";".join(row.get("issues", []))})

    per_class = {}
    for label in CLASSES:
        label_rows = [record for record in records if record["label"] == label]
        per_class[label] = {
            "display_name": DISPLAY_NAMES[label],
            "total": len(label_rows),
            "train": sum(1 for r in label_rows if r["split"] == "train"),
            "val": sum(1 for r in label_rows if r["split"] == "val"),
            "test": sum(1 for r in label_rows if r["split"] == "test"),
            "sources": dict(Counter(r["source"] for r in label_rows)),
        }

    source_counts = Counter(record["source"] for record in records)
    size_counts = Counter(f"{record['width']}x{record['height']}" for record in records)
    issue_counts = Counter(issue.split("_")[0] for item in all_issues for issue in item["issues"])
    blurry = [item for item in all_issues if any(i.startswith("low_resolution") for i in item["issues"])]
    mismatches = [
        item
        for item in all_issues
        if any("mismatch" in issue for issue in item["issues"])
    ]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "class_order": CLASSES,
        "display_names": DISPLAY_NAMES,
        "label_mapping": {
            "edge_impulse": {label: label for label in CLASSES},
            "realwaste": REALWASTE_LABELS,
        },
        "sources": {
            "edge_impulse": {
                "path": "Dataset/1",
                "description": "Edge Impulse public project 683243, testing split",
                "images": source_counts.get("edge_impulse", 0),
            },
            "realwaste": {
                "path": "Dataset/realwaste-main/RealWaste",
                "description": "RealWaste (Whyte's Gully facility), four matching categories",
                "images": source_counts.get("realwaste", 0),
            },
        },
        "totals": {
            "images": len(records),
            "train": len(split_rows["train"]),
            "val": len(split_rows["val"]),
            "test": len(split_rows["test"]),
            "excluded": len(scan_report.get("excluded", [])),
        },
        "per_class": per_class,
        "scan": scan_report,
        "duplicates": {
            key: value for key, value in dup_report.items()
        },
        "split_leakage": leakage,
        "image_sizes": dict(size_counts.most_common(10)),
        "quality": {
            "issue_counts": dict(issue_counts),
            "images_with_issues": len(all_issues),
            "low_resolution_images": len(blurry),
            "label_or_annotation_mismatches": mismatches[:50],
            "label_mismatch_count": len(mismatches),
            "label_normalized_multibox": scan_report.get("edge_impulse", {}).get("label_normalized_multibox", 0),
        },
        "excluded": scan_report.get("excluded", []),
        "notes": [
            "Dataset/1 provides only the Edge Impulse 'testing' split; its images are used for training after our own leakage-safe split.",
            "RealWaste images are 524x524 JPEG; Edge Impulse images are 640x640 JPEG.",
            "No source dataset file was modified or deleted.",
            "Duplicate groups are kept inside a single split to prevent leakage.",
        ],
    }
    write_json(DATA_DIR / "dataset_summary.json", summary)
    write_json(RESULTS_DIR / "data_quality_report.json", {
        "excluded": summary["excluded"],
        "quality": summary["quality"],
        "duplicates": summary["duplicates"],
        "split_leakage": summary["split_leakage"],
    })

    save_sample_montage(records, RESULTS_DIR / "dataset_samples.png")
    save_bbox_examples(records, RESULTS_DIR / "dataset_bbox_examples.png")

    print("\nDataset summary")
    print(f"  total: {summary['totals']['images']}  train: {summary['totals']['train']}  "
          f"val: {summary['totals']['val']}  test: {summary['totals']['test']}  "
          f"excluded: {summary['totals']['excluded']}")
    for label in CLASSES:
        row = per_class[label]
        print(f"  {DISPLAY_NAMES[label]:8s} total {row['total']:4d}  "
              f"train {row['train']:4d}  val {row['val']:3d}  test {row['test']:3d}  {row['sources']}")
    print(f"  low-resolution images (kept): {len(blurry)}")
    print(f"  label/annotation mismatches: {len(mismatches)}")
    print(f"  manifests: {MANIFEST_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()