"""Reader for the entity-level annotations in the MC-OCR CSV files."""

from __future__ import annotations

import ast
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.kie.post_processing import normalize_text, normalize_timestamp, parse_vnd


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
