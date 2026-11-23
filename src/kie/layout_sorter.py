"""Reading-order sorting for OCR text lines."""

from __future__ import annotations
from statistics import median
from src.utils.schemas import OCRLine


def sort_reading_order(lines: list[OCRLine] | tuple[OCRLine, ...]) -> list[OCRLine]:
    """Group lines by vertical position, then sort within each row from left to right."""
    if not lines:
        return []

    vertical = sorted(lines, key=lambda line: (line.center_y, line.bounds[0]))
    typical_height = median(line.height for line in vertical)
    rows: list[list[OCRLine]] = []

    for line in vertical:
        candidate_row = None
        smallest_gap = float("inf")
        for row in rows:
            row_center = sum(item.center_y for item in row) / len(row)
            tolerance = max(typical_height * 0.65, line.height * 0.55)
            gap = abs(line.center_y - row_center)
            if gap <= tolerance and gap < smallest_gap:
                candidate_row = row
                smallest_gap = gap
        if candidate_row is None:
            rows.append([line])
        else:
            candidate_row.append(line)

    rows.sort(key=lambda row: min(line.center_y for line in row))
    return [line for row in rows for line in sorted(row, key=lambda item: item.bounds[0])]
