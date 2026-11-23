"""Transparent spatial and pattern-based receipt entity extraction."""

from __future__ import annotations

from collections.abc import Iterable

from src.kie.post_processing import normalize_text, normalize_timestamp, parse_vnd
from src.utils.schemas import EntityResult, OCRLine


ENTITY_NAMES = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
_TOTAL_HINTS = ("tổng", "tong", "total", "thanh toán", "thanh toan", "phải t.toán", "phai t.toan")
_ADDRESS_HINTS = (
    "đ/c", "d/c", "địa chỉ", "dia chi", "đường", "duong", "phường", "phuong",
    "quận", "quan", "huyện", "huyen", "tỉnh", "tinh", "tp.", "thành phố", "thanh pho",
    "p.", "q.", "số ", "so ", "chợ", "cho ", "ấp ", "ap ", "thôn ", "thon ",
    "khu phố", "khu pho", "tổ ", "to ",
)


class RuleBasedExtractor:
    """Extract the four MC-OCR fields from ordered OCR lines."""

    def __init__(
        self,
        *,
        seller_top_fraction: float = 0.3,
        address_top_fraction: float = 0.55,
        total_neighbor_lines: int = 2,
    ) -> None:
        self.seller_top_fraction = seller_top_fraction
        self.address_top_fraction = address_top_fraction
        self.total_neighbor_lines = max(0, int(total_neighbor_lines))

    def extract(self, lines: Iterable[OCRLine], image_height: int) -> dict[str, EntityResult]:
        """Return normalized entities while retaining source line identifiers."""
        ordered_lines = list(lines)
        entities = {name: EntityResult(value=None) for name in ENTITY_NAMES}
        if not ordered_lines:
            return entities

        timestamp = self._extract_timestamp(ordered_lines)
        total_cost = self._extract_total(ordered_lines)
        address = self._extract_address(ordered_lines, image_height)
        seller = self._extract_seller(
            ordered_lines,
            image_height,
            excluded={*timestamp.evidence_line_ids, *total_cost.evidence_line_ids, *address.evidence_line_ids},
        )
        entities.update(
            {
                "SELLER": seller,
                "ADDRESS": address,
                "TIMESTAMP": timestamp,
                "TOTAL_COST": total_cost,
            }
        )
        return entities

    @staticmethod
    def _extract_timestamp(lines: list[OCRLine]) -> EntityResult:
        """Select the first line containing a parseable date or timestamp."""
        for line in lines:
            value = normalize_timestamp(line.text)
            if value:
                return EntityResult(value=value, evidence_line_ids=(line.line_id,))
        return EntityResult(value=None)

    def _extract_total(self, lines: list[OCRLine]) -> EntityResult:
        """Find a monetary value near a total or payment anchor."""
        normalized = [normalize_text(line.text).casefold() for line in lines]
        for index, text in enumerate(normalized):
            if not any(hint in text for hint in _TOTAL_HINTS):
                continue
            end = min(len(lines), index + self.total_neighbor_lines + 1)
            for candidate_index in range(index, end):
                if normalize_timestamp(lines[candidate_index].text):
                    continue
                value = parse_vnd(lines[candidate_index].text)
                if value is not None:
                    evidence = tuple(dict.fromkeys((lines[index].line_id, lines[candidate_index].line_id)))
                    return EntityResult(value=value, evidence_line_ids=evidence)
        return EntityResult(value=None)

    def _extract_address(self, lines: list[OCRLine], image_height: int) -> EntityResult:
        """Join address-like lines in the upper portion of the receipt."""
        candidates = []
        for line in lines:
            normalized = normalize_text(line.text).casefold()
            if line.center_y > image_height * self.address_top_fraction:
                continue
            if any(hint in normalized for hint in _ADDRESS_HINTS):
                candidates.append(line)
        if not candidates:
            return EntityResult(value=None)
        value = normalize_text(" ".join(line.text for line in candidates))
        return EntityResult(value=value or None, evidence_line_ids=tuple(line.line_id for line in candidates))

    def _extract_seller(
        self,
        lines: list[OCRLine],
        image_height: int,
        *,
        excluded: set[int],
    ) -> EntityResult:
        """Choose the first remaining text line in the receipt's top region."""
        for line in lines:
            if line.line_id in excluded or line.center_y > image_height * self.seller_top_fraction:
                continue
            normalized = normalize_text(line.text).casefold()
            if any(hint in normalized for hint in _ADDRESS_HINTS):
                continue
            if any(hint in normalized for hint in _TOTAL_HINTS):
                continue
            if normalize_timestamp(line.text):
                continue
            value = normalize_text(line.text)
            if value:
                return EntityResult(value=value, evidence_line_ids=(line.line_id,))
        return EntityResult(value=None)
