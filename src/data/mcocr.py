"""Reader for the entity-level annotations in the MC-OCR CSV files."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from PIL import Image

from src.kie.layout_sorter import sort_reading_order
from src.kie.model_extractor import BIO_LABELS, LABEL2ID, normalize_bbox
from src.kie.post_processing import normalize_text, normalize_timestamp, parse_vnd
from src.utils.schemas import OCRLine


FIELD_NAMES = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
ANNOTATION_SEPARATOR = "|||"


@dataclass(frozen=True)
class AnnotationLine:
    """One MC-OCR entity annotation, including one or more polygon rings."""

    label: str
    text: str
    polygons: tuple[tuple[tuple[float, float], ...], ...]


@dataclass(frozen=True)
class MCocrSample:
    """One receipt row and its associated annotation lines."""

    img_id: str
    image_path: Path
    annotations: tuple[AnnotationLine, ...]
    image_quality: float | None = None

    def expected_entities(self) -> dict[str, str | int | None]:
        """Build normalized target values from the labeled entity lines."""
        grouped: dict[str, list[str]] = {name: [] for name in FIELD_NAMES}
        for annotation in self.annotations:
            if annotation.label in grouped and annotation.text.strip():
                grouped[annotation.label].append(annotation.text.strip())

        seller = normalize_text(" ".join(grouped["SELLER"])) or None
        address = normalize_text(" ".join(grouped["ADDRESS"])) or None
        timestamp = next(
            (value for text in grouped["TIMESTAMP"] if (value := normalize_timestamp(text))),
            None,
        )
        total_cost = next(
            (value for text in reversed(grouped["TOTAL_COST"]) if (value := parse_vnd(text)) is not None),
            None,
        )
        return {
            "SELLER": seller,
            "ADDRESS": address,
            "TIMESTAMP": timestamp,
            "TOTAL_COST": total_cost,
        }


def _is_missing(value: Any) -> bool:
    """Return whether a CSV value is empty or a floating-point NaN."""
    return value is None or (isinstance(value, float) and math.isnan(value)) or str(value).strip() == ""


def _split_values(value: Any) -> list[str]:
    """Split the delimiter-separated annotation fields without dropping positions."""
    if _is_missing(value):
        return []
    return [part.strip() for part in str(value).split(ANNOTATION_SEPARATOR)]


def _to_polygons(annotation: dict[str, Any]) -> tuple[tuple[tuple[float, float], ...], ...]:
    """Convert MC-OCR segmentation or its fallback bounding box to polygon rings."""
    segmentation = annotation.get("segmentation") or []
    if segmentation and isinstance(segmentation[0], (int, float)):
        segmentation = [segmentation]

    rings: list[tuple[tuple[float, float], ...]] = []
    for ring in segmentation:
        if not isinstance(ring, (list, tuple)) or len(ring) < 6 or len(ring) % 2:
            continue
        points = tuple(
            (float(ring[index]), float(ring[index + 1]))
            for index in range(0, len(ring), 2)
        )
        if len(points) >= 3:
            rings.append(points)

    if rings:
        return tuple(rings)

    bbox = annotation.get("bbox") or []
    if len(bbox) == 4:
        x, y, width, height = (float(value) for value in bbox)
        return (((x, y), (x + width, y), (x + width, y + height), (x, y + height)),)
    return ()


def parse_annotation_row(row: dict[str, Any], image_dir: str | Path) -> MCocrSample:
    """Parse one CSV row and validate parallel annotation fields."""
    img_id = str(row.get("img_id", "")).strip()
    if not img_id:
        raise ValueError("MC-OCR row has no img_id")

    polygons_value = row.get("anno_polygons")
    raw_polygons: Iterable[dict[str, Any]]
    if _is_missing(polygons_value) or str(polygons_value).strip() == "[]":
        raw_polygons = []
    else:
        try:
            parsed = ast.literal_eval(str(polygons_value))
        except (SyntaxError, ValueError) as error:
            raise ValueError(f"Invalid anno_polygons for {img_id}") from error
        if not isinstance(parsed, list):
            raise ValueError(f"anno_polygons for {img_id} must be a list")
        raw_polygons = parsed

    texts = _split_values(row.get("anno_texts"))
    labels = _split_values(row.get("anno_labels"))
    polygons = list(raw_polygons)
    if not labels and not polygons:
        texts = []
    if not (len(texts) == len(labels) == len(polygons)):
        raise ValueError(
            f"Annotation lengths differ for {img_id}: "
            f"texts={len(texts)}, labels={len(labels)}, polygons={len(polygons)}"
        )

    annotations = []
    for label, text, polygon in zip(labels, texts, polygons):
        normalized_label = "TOTAL_COST" if label == "TOTAL_TOTAL_COST" else label
        annotations.append(
            AnnotationLine(
                label=normalized_label,
                text=text,
                polygons=_to_polygons(polygon),
            )
        )

    quality_value = row.get("anno_image_quality")
    try:
        quality = None if _is_missing(quality_value) else float(quality_value)
    except (TypeError, ValueError):
        quality = None

    return MCocrSample(
        img_id=img_id,
        image_path=Path(image_dir) / img_id,
        annotations=tuple(annotations),
        image_quality=quality,
    )


def load_mcrocr_samples(csv_path: str | Path, image_dir: str | Path) -> list[MCocrSample]:
    """Read an MC-OCR CSV split and parse its entity annotations."""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"MC-OCR CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [parse_annotation_row(row, image_dir) for row in rows]


_VIETNAMESE_EXTRA_CHARS = (
    "aàáảãạăằắẳẵặâầấẩẫậ"
    "eèéẻẽẹêềếểễệ"
    "iìíỉĩị"
    "oòóỏõọôồốổỗộơờớởỡợ"
    "uùúủũụưừứửữự"
    "yỳýỷỹỵ"
    "đ"
)
_ASCII_BASE_CHARS = (
    "0123456789"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
    " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)


def _load_split_manifest(split_json: Path) -> tuple[list[str], list[str]]:
    if not split_json.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {split_json}. Run `python -m src.data.split_dataset` first."
        )
    payload = json.loads(split_json.read_text(encoding="utf-8"))
    splits = payload.get("splits", {})
    train_ids = list(splits.get("train", []))
    val_ids = list(splits.get("val", []))
    if not train_ids or not val_ids:
        raise ValueError(f"Invalid or empty splits in {split_json}")
    return train_ids, val_ids


def _rel_path(target: Path, base_dir: Path) -> str:
    return Path(os.path.relpath(target.resolve(), base_dir.resolve())).as_posix()


def _index_by_stem(directory: Path, extensions: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    return {
        path.stem.casefold(): path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.casefold() in extensions
    }


def _polygon_area(points: Sequence[Sequence[float]]) -> float:
    if len(points) < 3:
        return 0.0
    return 0.5 * abs(
        sum(
            points[i][0] * points[(i + 1) % len(points)][1]
            - points[(i + 1) % len(points)][0] * points[i][1]
            for i in range(len(points))
        )
    )


def prepare_detection_dataset(
    *,
    split_json: Path,
    image_dir: Path,
    label_dir: Path,
    output_dir: Path,
) -> dict[str, int]:
    """Prepare PaddleX TextDetDataset manifests (train.txt, val.txt) from text_detector."""
    train_ids, val_ids = _load_split_manifest(split_json)
    image_index = _index_by_stem(image_dir, {".jpg", ".jpeg", ".png", ".bmp"})
    label_index = _index_by_stem(label_dir, {".txt"})

    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "train_images": 0,
        "val_images": 0,
        "train_boxes": 0,
        "val_boxes": 0,
        "skipped_empty_files": 0,
        "clamped_coords": 0,
    }

    for split_name, split_ids in (("train", train_ids), ("val", val_ids)):
        lines_out: list[str] = []
        for image_id in split_ids:
            stem = Path(image_id).stem.casefold()
            img_path = image_index.get(stem)
            lbl_path = label_index.get(stem)
            if img_path is None or lbl_path is None:
                continue

            with Image.open(img_path) as img:
                width, height = img.size

            annotations: list[dict[str, Any]] = []
            for raw_line in lbl_path.read_text(encoding="utf-8-sig").splitlines():
                raw_line = raw_line.strip().rstrip(",")
                if not raw_line:
                    continue
                try:
                    coords = [float(val.strip()) for val in raw_line.split(",")]
                except ValueError:
                    continue
                if len(coords) < 6 or len(coords) % 2:
                    continue

                points: list[list[int]] = []
                for idx in range(0, len(coords), 2):
                    x_raw, y_raw = coords[idx], coords[idx + 1]
                    x_clamped = max(0, min(width, int(round(x_raw))))
                    y_clamped = max(0, min(height, int(round(y_raw))))
                    if x_clamped != int(round(x_raw)) or y_clamped != int(round(y_raw)):
                        stats["clamped_coords"] += 1
                    points.append([x_clamped, y_clamped])

                if _polygon_area(points) < 1.0:
                    continue
                annotations.append({"points": points, "transcription": "text"})

            if not annotations:
                stats["skipped_empty_files"] += 1
                continue

            rel_img = _rel_path(img_path, output_dir)
            lines_out.append(f"{rel_img}\t{json.dumps(annotations, ensure_ascii=False)}")
            stats[f"{split_name}_images"] += 1
            stats[f"{split_name}_boxes"] += len(annotations)

        (output_dir / f"{split_name}.txt").write_text(
            "\n".join(lines_out) + ("\n" if lines_out else ""),
            encoding="utf-8",
            newline="\n",
        )
    return stats


def _load_recognition_transcript_map(
    crop_dir: Path,
    csv_path: Path,
    source_image_dir: Path,
) -> dict[str, str]:
    """Load crop filename -> normalized transcript from rec txt manifests and CSV fallback."""
    transcript_by_name: dict[str, str] = {}
    for txt_name in ("text_recognition_train_data.txt", "text_recognition_val_data.txt"):
        txt_path = crop_dir / txt_name
        if not txt_path.is_file():
            continue
        for line in txt_path.read_text(encoding="utf-8-sig").splitlines():
            if "\t" not in line:
                continue
            crop_name, text = line.split("\t", 1)
            cleaned = normalize_text(text)
            if cleaned:
                transcript_by_name[crop_name.strip().casefold()] = cleaned

    crop_image_dir = crop_dir / "images" if (crop_dir / "images").is_dir() else crop_dir

    if csv_path.is_file():
        samples = load_mcrocr_samples(csv_path, source_image_dir)
        by_stem = {
            Path(sample.img_id).stem.casefold(): [normalize_text(ann.text) for ann in sample.annotations]
            for sample in samples
        }
        for crop_path in crop_image_dir.iterdir():
            if not crop_path.is_file() or crop_path.suffix.casefold() not in {".jpg", ".jpeg", ".png"}:
                continue
            key = crop_path.name.casefold()
            if key in transcript_by_name or "_" not in crop_path.stem:
                continue
            stem, idx_str = crop_path.stem.rsplit("_", 1)
            if idx_str.isdigit():
                texts = by_stem.get(stem.casefold(), [])
                idx = int(idx_str)
                if idx < len(texts) and texts[idx]:
                    transcript_by_name[key] = texts[idx]
    return transcript_by_name


def prepare_recognition_dataset(
    *,
    split_json: Path,
    crop_dir: Path,
    csv_path: Path,
    source_image_dir: Path,
    output_dir: Path,
) -> dict[str, int]:
    """Prepare PaddleX MSTextRecDataset manifests (train.txt, val.txt, dict.txt)."""
    train_ids, val_ids = _load_split_manifest(split_json)
    train_stems = {Path(item).stem.casefold() for item in train_ids}
    val_stems = {Path(item).stem.casefold() for item in val_ids}

    transcript_map = _load_recognition_transcript_map(crop_dir, csv_path, source_image_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[str] = []
    val_rows: list[str] = []
    observed_chars: set[str] = set()
    skipped = 0

    crop_image_dir = crop_dir / "images" if (crop_dir / "images").is_dir() else crop_dir
    crop_files = sorted(
        (
            path
            for path in crop_image_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in {".jpg", ".jpeg", ".png", ".bmp"}
        ),
        key=lambda path: path.name.casefold(),
    )
    for crop_path in crop_files:
        if "_" not in crop_path.stem:
            skipped += 1
            continue
        stem = crop_path.stem.rsplit("_", 1)[0].casefold()
        transcript = transcript_map.get(crop_path.name.casefold(), "")
        if not transcript:
            skipped += 1
            continue

        rel_crop = _rel_path(crop_path, output_dir)
        row = f"{rel_crop}\t{transcript}"
        if stem in train_stems:
            train_rows.append(row)
        elif stem in val_stems:
            val_rows.append(row)
        else:
            continue
        observed_chars.update(transcript)

    # Compact Vietnamese receipt dictionary (excludes spaces; PaddleOCR handles space via use_space_char).
    vocab: set[str] = set(_ASCII_BASE_CHARS)
    vocab.update(_VIETNAMESE_EXTRA_CHARS)
    vocab.update(_VIETNAMESE_EXTRA_CHARS.upper())
    vocab.update(observed_chars)
    vocab.discard(" ")
    sorted_chars = sorted(vocab, key=lambda ch: (ord(ch), ch))

    (output_dir / "train.txt").write_text(
        "\n".join(train_rows) + ("\n" if train_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "val.txt").write_text(
        "\n".join(val_rows) + ("\n" if val_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    (output_dir / "dict.txt").write_text(
        "\n".join(sorted_chars),
        encoding="utf-8",
        newline="\n",
    )

    return {
        "train_crops": len(train_rows),
        "val_crops": len(val_rows),
        "skipped_crops": skipped,
        "dict_size": len(sorted_chars),
    }


def load_kie_tsv(tsv_path: Path) -> list[dict[str, Any]]:
    """Safely parse an MC-OCR KIE .tsv file containing unquoted commas in transcripts."""
    rows: list[dict[str, Any]] = []
    for raw_line in tsv_path.read_text(encoding="utf-8-sig").splitlines():
        if not raw_line.strip():
            continue
        fields = raw_line.split(",")
        if len(fields) < 11:
            continue
        try:
            coords = [float(val.strip()) for val in fields[1:9]]
        except ValueError:
            continue
        text = normalize_text(",".join(fields[9:-1]))
        label = fields[-1].strip().upper()
        if label == "TOTAL_TOTAL_COST":
            label = "TOTAL_COST"
        if label not in {"SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST", "OTHER"}:
            label = "OTHER"
        polygon = tuple((coords[i], coords[i + 1]) for i in range(0, 8, 2))
        rows.append({"text": text, "label": label, "polygon": polygon})
    return rows


def _backfill_kie_entities_from_csv(
    records: list[dict[str, Any]],
    sample: MCocrSample | None,
) -> tuple[list[dict[str, Any]], int, int]:
    """Backfill empty entity transcripts from CSV and drop empty OTHER rows."""
    repaired_entities = 0
    dropped_empty_other = 0

    csv_texts_by_label: dict[str, list[str]] = {name: [] for name in FIELD_NAMES}
    if sample is not None:
        for ann in sample.annotations:
            if ann.label in csv_texts_by_label and ann.text.strip():
                csv_texts_by_label[ann.label].append(normalize_text(ann.text))

    label_cursors: dict[str, int] = {name: 0 for name in FIELD_NAMES}
    # Sort top-to-bottom so entity cursor aligns roughly with CSV reading/annotation order.
    indexed_records = list(enumerate(records))
    indexed_records.sort(
        key=lambda item: (
            sum(pt[1] for pt in item[1]["polygon"]) / 4.0,
            sum(pt[0] for pt in item[1]["polygon"]) / 4.0,
        )
    )

    cleaned: list[dict[str, Any]] = []
    for _, rec in indexed_records:
        label = rec["label"]
        text = rec["text"]
        if label in csv_texts_by_label:
            cursor = label_cursors[label]
            candidates = csv_texts_by_label[label]
            if not text and cursor < len(candidates):
                text = candidates[cursor]
                repaired_entities += 1
            label_cursors[label] += 1

        if not text:
            if label == "OTHER":
                dropped_empty_other += 1
            continue
        cleaned.append({"text": text, "label": label, "polygon": rec["polygon"]})

    return cleaned, repaired_entities, dropped_empty_other


def prepare_kie_dataset(
    *,
    split_json: Path,
    kie_image_dir: Path,
    kie_tsv_dir: Path,
    csv_path: Path,
    train_image_dir: Path,
    output_dir: Path,
) -> dict[str, int]:
    """Prepare LayoutLMv3 BIO-tagged JSONL manifests (train.jsonl, val.jsonl)."""
    train_ids, val_ids = _load_split_manifest(split_json)
    image_index = _index_by_stem(kie_image_dir, {".jpg", ".jpeg", ".png", ".bmp"})
    tsv_index = _index_by_stem(kie_tsv_dir, {".tsv"})
    csv_samples = {
        Path(sample.img_id).stem.casefold(): sample
        for sample in load_mcrocr_samples(csv_path, train_image_dir)
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "train_docs": 0,
        "val_docs": 0,
        "train_words": 0,
        "val_words": 0,
        "repaired_entity_lines": 0,
        "dropped_empty_other": 0,
        "skipped_missing_or_empty": 0,
    }

    for split_name, split_ids in (("train", train_ids), ("val", val_ids)):
        jsonl_lines: list[str] = []
        for image_id in split_ids:
            stem = Path(image_id).stem.casefold()
            img_path = image_index.get(stem)
            tsv_path = tsv_index.get(stem)
            sample = csv_samples.get(stem)
            if img_path is None or tsv_path is None:
                stats["skipped_missing_or_empty"] += 1
                continue

            raw_records = load_kie_tsv(tsv_path)
            cleaned_records, repaired, dropped = _backfill_kie_entities_from_csv(raw_records, sample)
            stats["repaired_entity_lines"] += repaired
            stats["dropped_empty_other"] += dropped
            if not cleaned_records:
                stats["skipped_missing_or_empty"] += 1
                continue

            with Image.open(img_path) as img:
                width, height = img.size

            ocr_lines = [
                OCRLine(line_id=idx, polygon=rec["polygon"], text=rec["text"])
                for idx, rec in enumerate(cleaned_records)
            ]
            ordered_lines = sort_reading_order(ocr_lines)
            label_by_id = {idx: rec["label"] for idx, rec in enumerate(cleaned_records)}

            words: list[str] = []
            bboxes: list[list[int]] = []
            word_labels: list[int] = []
            line_ids: list[int] = []

            for line in ordered_lines:
                entity_label = label_by_id[line.line_id]
                line_words = line.text.split()
                if not line_words:
                    continue
                norm_box = normalize_bbox(line.bounds, width, height)
                for word_pos, word in enumerate(line_words):
                    if entity_label == "OTHER":
                        bio_tag = "O"
                    elif word_pos == 0:
                        bio_tag = f"B-{entity_label}"
                    else:
                        bio_tag = f"I-{entity_label}"
                    words.append(word)
                    bboxes.append(norm_box)
                    word_labels.append(LABEL2ID[bio_tag])
                    line_ids.append(line.line_id)

            if not words:
                stats["skipped_missing_or_empty"] += 1
                continue

            doc = {
                "img_id": image_id,
                "image_path": _rel_path(img_path, output_dir),
                "image_width": width,
                "image_height": height,
                "words": words,
                "bboxes": bboxes,
                "labels": word_labels,
                "line_ids": line_ids,
                "expected_entities": sample.expected_entities() if sample is not None else {},
            }
            jsonl_lines.append(json.dumps(doc, ensure_ascii=False))
            stats[f"{split_name}_docs"] += 1
            stats[f"{split_name}_words"] += len(words)

        (output_dir / f"{split_name}.jsonl").write_text(
            "\n".join(jsonl_lines) + ("\n" if jsonl_lines else ""),
            encoding="utf-8",
            newline="\n",
        )

    (output_dir / "label_list.txt").write_text(
        "\n".join(BIO_LABELS) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return stats


def prepare_all(
    *,
    project_root: Path | None = None,
    split_json: Path | None = None,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Run preprocessing for detection, recognition, and KIE under data/prepared/."""
    root = (project_root or Path(__file__).resolve().parents[2]).resolve()
    data_dir = root / "data"
    resolved_split = split_json or (data_dir / "split" / "mcocr_split.json")
    resolved_out = output_root or (data_dir / "prepared")

    det_stats = prepare_detection_dataset(
        split_json=resolved_split,
        image_dir=data_dir / "text_detector" / "imgs",
        label_dir=data_dir / "text_detector" / "txt",
        output_dir=resolved_out / "det",
    )
    rec_stats = prepare_recognition_dataset(
        split_json=resolved_split,
        crop_dir=data_dir / "text_recognition_mcocr_data",
        csv_path=data_dir / "mcocr_train_df.csv",
        source_image_dir=data_dir / "train_images",
        output_dir=resolved_out / "rec",
    )
    kie_stats = prepare_kie_dataset(
        split_json=resolved_split,
        kie_image_dir=data_dir / "kie_data" / "images",
        kie_tsv_dir=data_dir / "kie_data" / "boxes_and_transcripts",
        csv_path=data_dir / "mcocr_train_df.csv",
        train_image_dir=data_dir / "train_images",
        output_dir=resolved_out / "kie",
    )

    summary = {"det": det_stats, "rec": rec_stats, "kie": kie_stats}
    resolved_out.mkdir(parents=True, exist_ok=True)
    (resolved_out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint to prepare MC-OCR datasets for PP-OCR det/rec and LayoutLMv3."""
    parser = argparse.ArgumentParser(description="Prepare MC-OCR datasets for fine-tuning.")
    parser.add_argument("--split-json", default="data/split/mcocr_split.json")
    parser.add_argument("--output-dir", default="data/prepared")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    split_path = Path(args.split_json)
    if not split_path.is_absolute():
        split_path = root / split_path
    out_path = Path(args.output_dir)
    if not out_path.is_absolute():
        out_path = root / out_path

    summary = prepare_all(project_root=root, split_json=split_path, output_root=out_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
