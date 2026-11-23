"""Visualization helpers for OCR lines and MC-OCR entity annotations."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from src.data.mcocr import AnnotationLine
from src.utils.schemas import ReceiptResult


ENTITY_COLORS = {
    "SELLER": (39, 130, 232),
    "ADDRESS": (239, 144, 38),
    "TIMESTAMP": (150, 90, 206),
    "TOTAL_COST": (225, 64, 64),
}
RAW_LINE_COLOR = (90, 160, 90)


def draw_receipt_result(image_path: str | Path, result: ReceiptResult) -> Image.Image:
    """Draw OCR polygons and field-specific evidence on a receipt image."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    evidence_to_entity: dict[int, str] = {}
    for entity_name, entity in result.entities.items():
        for line_id in entity.evidence_line_ids:
            evidence_to_entity[line_id] = entity_name

    for line in result.raw_lines:
        color = ENTITY_COLORS.get(evidence_to_entity.get(line.line_id, ""), RAW_LINE_COLOR)
        points = [(int(x), int(y)) for x, y in line.polygon]
        if len(points) < 3:
            continue
        draw.polygon(points, outline=color, width=3)
        left = min(point[0] for point in points)
        top = max(0, min(point[1] for point in points) - 16)
        draw.text((left + 1, top), str(line.line_id), fill=color)
    return image


def draw_ground_truth_annotations(
    image_path: str | Path,
    annotations: tuple[AnnotationLine, ...] | list[AnnotationLine],
) -> Image.Image:
    """Draw the entity polygons from one MC-OCR row."""
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for index, annotation in enumerate(annotations):
        color = ENTITY_COLORS.get(annotation.label, RAW_LINE_COLOR)
        for polygon in annotation.polygons:
            points = [(int(x), int(y)) for x, y in polygon]
            if len(points) >= 3:
                draw.polygon(points, outline=color, width=3)
                draw.text((min(point[0] for point in points) + 1, min(point[1] for point in points)),
                          f"{annotation.label}:{index}", fill=color)
    return image
