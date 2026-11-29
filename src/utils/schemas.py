"""Stable data structures shared by the OCR pipeline modules."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OCRLine:
    """One recognized text line and its coordinates in the source image."""

    line_id: int
    polygon: tuple[tuple[float, float], ...]
    text: str
    confidence: float | None = None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return the polygon bounds as left, top, right, and bottom."""
        xs = [point[0] for point in self.polygon]
        ys = [point[1] for point in self.polygon]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def center_y(self) -> float:
        """Return the vertical center of the line bounds."""
        _, top, _, bottom = self.bounds
        return (top + bottom) / 2.0

    @property
    def height(self) -> float:
        """Return the height of the line bounds."""
        _, top, _, bottom = self.bounds
        return max(1.0, bottom - top)


@dataclass(frozen=True)
class EntityResult:
    """An extracted field and the OCR lines that support it."""

    value: str | int | None
    evidence_line_ids: tuple[int, ...] = ()
    confidence: float | None = None
    source: str = "rule"


@dataclass(frozen=True)
class ReceiptResult:
    """End-to-end OCR and key-information results for one receipt image."""

    image_path: Path
    image_width: int
    image_height: int
    raw_lines: tuple[OCRLine, ...]
    ordered_lines: tuple[OCRLine, ...]
    entities: dict[str, EntityResult]

    def to_dict(self) -> dict[str, Any]:
        """Convert the result into JSON-friendly Python values."""
        def line_payload(line: OCRLine) -> dict[str, Any]:
            return {
                "line_id": line.line_id,
                "polygon": [list(point) for point in line.polygon],
                "text": line.text,
                "confidence": line.confidence,
            }

        return {
            "image_path": str(self.image_path),
            "image_size": {"width": self.image_width, "height": self.image_height},
            "raw_lines": [line_payload(line) for line in self.raw_lines],
            "ordered_lines": [line_payload(line) for line in self.ordered_lines],
            "entities": {
                name: {
                    "value": entity.value,
                    "confidence": entity.confidence,
                    "source": entity.source,
                    "evidence_line_ids": list(entity.evidence_line_ids),
                }
                for name, entity in self.entities.items()
            },
        }
