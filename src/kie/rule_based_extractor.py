"""Transparent spatial and pattern-based receipt entity extraction."""

from __future__ import annotations

import re
from collections.abc import Iterable

from src.kie.post_processing import (
    money_candidates,
    normalize_search_text,
    normalize_text,
    normalize_timestamp,
    parse_vnd,
)
from src.utils.schemas import EntityResult, OCRLine


ENTITY_NAMES = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")

# Priority lets an explicit amount due beat a subtotal when both appear on a receipt.
# Accent folding allows OCR variants such as "Tổng tiển" or "Tông tiền" to match.
_TOTAL_HINTS = (
    ("phải thanh toán", 5),
    ("phai t.toan", 5),
    ("khách phải trả", 5),
    ("tổng thanh toán", 5),
    ("tổng tiền thanh toán", 5),
    ("grand total", 5),
    ("amount due", 5),
    ("total due", 5),
    ("total payment", 5),
    ("thanh toán", 4),
    ("phải trả", 4),
    ("tổng tiền", 3),
    ("tông tiền", 3),
    ("tong tien", 3),
    ("tổng cộng", 3),
    ("total", 1),
)
_TOTAL_EXCLUSIONS = (
    "tổng số mặt hàng",
    "tổng số lượng",
    "tổng số sản phẩm",
    "tổng số món",
    "total number of items",
    "total items",
    "total quantity",
    "total qty",
    "item count",
    "số mặt hàng",
    "phương thức thanh toán",
    "hình thức thanh toán",
)
_ADDRESS_HINTS = (
    "đ/c", "d/c", "địa chỉ", "dia chi", "đường", "duong", "phường", "phuong",
    "quận", "quan", "huyện", "huyen", "tỉnh", "tinh", "tp.", "thành phố", "thanh pho",
    "p.", "q.", "số ", "so ", "chợ", "cho ", "ấp ", "ap ", "thôn ", "thon ",
    "khu phố", "khu pho", "tổ ", "to ",
)
_SELLER_BUSINESS_HINTS = (
    "công ty", "cty", "tnhh", "cổ phần", "cửa hàng", "siêu thị", "shop", "mart",
    "market", "store", "minimart", "pharmacy", "nhà thuốc", "restaurant", "nhà hàng",
)
_SELLER_GENERIC_HINTS = (
    "hóa đơn", "phiếu tính tiền", "receipt", "invoice", "bill", "cashier", "thu ngân",
    "khách hàng", "customer", "cảm ơn", "xin cảm ơn", "thank you", "kính chào",
    "chào mừng", "mã số thuế", "mst", "hotline", "điện thoại", "phone", "tel",
    "website", "www",
)
_AMOUNT_DECORATION_RE = re.compile(r"[\d\s.,:+\-()/\[\]₫$]+")
_CURRENCY_WORD_RE = re.compile(r"\b(?:vnd|dong|d)\b", re.IGNORECASE)


def _phrase_pattern(phrase: str) -> re.Pattern[str]:
    """Build a token-bounded pattern after accent normalization."""
    normalized = normalize_search_text(phrase)
    return re.compile(r"(?<![a-z0-9])" + re.escape(normalized) + r"(?![a-z0-9])")


def _contains_phrase(text: str, phrases: Iterable[str]) -> bool:
    normalized = normalize_search_text(text)
    return any(_phrase_pattern(phrase).search(normalized) for phrase in phrases)


def _total_anchors(text: str) -> list[tuple[int, int, int]]:
    """Return non-excluded (priority, start, end) total-label matches."""
    normalized = normalize_search_text(text)
    excluded_spans = [
        match.span()
        for phrase in _TOTAL_EXCLUSIONS
        for match in _phrase_pattern(phrase).finditer(normalized)
    ]
    anchors = []
    for phrase, priority in _TOTAL_HINTS:
        for match in _phrase_pattern(phrase).finditer(normalized):
            if any(start <= match.start() and match.end() <= end for start, end in excluded_spans):
                continue
            anchors.append((priority, match.start(), match.end()))
    return sorted(anchors, key=lambda item: (-item[0], item[1], -item[2]))


def _has_address_hint(text: str) -> bool:
    return _contains_phrase(text, _ADDRESS_HINTS)


def _parse_neighbor_amount(text: str) -> int | None:
    """Parse a nearby line only when it consists of one amount and currency decoration."""
    if normalize_timestamp(text) or _total_anchors(text):
        return None
    normalized = normalize_search_text(text).casefold()
    if _contains_phrase(normalized, _TOTAL_EXCLUSIONS):
        return None

    candidates = money_candidates(text)
    if len(candidates) != 1:
        return None

    remainder = _AMOUNT_DECORATION_RE.sub("", normalized)
    remainder = _CURRENCY_WORD_RE.sub("", remainder)
    if remainder:
        return None

    token = candidates[0][0]
    digits = re.sub(r"\D", "", token)
    has_currency = bool(re.search(r"(?:vnd|dong|d|₫|\$)", normalized))
    has_grouping = any(separator in token for separator in (".", ",", " "))
    if not has_currency and not has_grouping and len(digits) < 4:
        return None
    return candidates[0][1]


class RuleBasedExtractor:
    """Extract the four MC-OCR fields from ordered OCR lines."""

    def __init__(
        self,
        *,
        seller_top_fraction: float = 0.4,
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
        """Find a payable amount using a specific total label and its following value."""
        candidates = []
        for index, line in enumerate(lines):
            for priority, start, end in _total_anchors(line.text):
                candidates.append((priority, index, start, end))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        for _, index, _, end in candidates:
            anchor_line = lines[index]
            # Accent folding removes combining marks without changing Vietnamese character count.
            suffix = normalize_text(anchor_line.text)[end:]
            value = parse_vnd(suffix)
            if value is not None and not normalize_timestamp(suffix):
                return EntityResult(value=value, evidence_line_ids=(anchor_line.line_id,))

            neighbor_end = min(len(lines), index + self.total_neighbor_lines + 1)
            for candidate_index in range(index + 1, neighbor_end):
                value = _parse_neighbor_amount(lines[candidate_index].text)
                if value is not None:
                    evidence = (anchor_line.line_id, lines[candidate_index].line_id)
                    return EntityResult(value=value, evidence_line_ids=tuple(dict.fromkeys(evidence)))
        return EntityResult(value=None)

    def _extract_address(self, lines: list[OCRLine], image_height: int) -> EntityResult:
        """Join address-like lines in the upper portion of the receipt."""
        candidates = []
        for line in lines:
            if line.center_y > image_height * self.address_top_fraction:
                continue
            if _has_address_hint(line.text):
                candidates.append(line)
        if not candidates:
            return EntityResult(value=None)
        value = normalize_text(" ".join(line.text for line in candidates))
        return EntityResult(value=value or None, evidence_line_ids=tuple(line.line_id for line in candidates))

    @staticmethod
    def _seller_name_score(line: OCRLine, near_address: bool) -> int:
        """Score plausible merchant-name lines; OCR confidence alone never qualifies a line."""
        text = normalize_text(line.text)
        folded = normalize_search_text(text)
        if (
            normalize_timestamp(text)
            or _has_address_hint(text)
            or _total_anchors(text)
            or _contains_phrase(text, _SELLER_GENERIC_HINTS)
        ):
            return 0

        latin_letters = [character for character in folded if "a" <= character <= "z"]
        alphanumeric = [character for character in folded if character.isalnum()]
        digits = sum(character.isdigit() for character in folded)
        if len(latin_letters) < 2 or not alphanumeric:
            return 0
        if len(latin_letters) / len(alphanumeric) < 0.4 or digits > len(latin_letters):
            return 0

        tokens = re.findall(r"[a-z0-9]+", folded)
        has_business_hint = _contains_phrase(text, _SELLER_BUSINESS_HINTS)
        if len(tokens) > 8 and not has_business_hint:
            return 0

        score = 0
        if len(tokens) <= 6 and len(text) <= 60:
            score += 1
        if has_business_hint:
            score += 2
        if len(tokens) == 1 and len(latin_letters) >= 4:
            score += 1

        original_latin = [
            character
            for character in text
            if "a" <= normalize_search_text(character) <= "z"
        ]
        if original_latin:
            uppercase_ratio = sum(character.isupper() for character in original_latin) / len(original_latin)
            word_initials = [
                next((character for character in word if character.isalpha()), "")
                for word in text.split()
            ]
            title_case = bool(word_initials) and all(character.isupper() for character in word_initials)
            camel_case = bool(re.search(r"[a-z][A-Z]", text))
            if uppercase_ratio >= 0.6 or (title_case and len(tokens) <= 4) or camel_case:
                score += 1
        if near_address:
            score += 1
        return score

    def _extract_seller(
        self,
        lines: list[OCRLine],
        image_height: int,
        *,
        excluded: set[int],
    ) -> EntityResult:
        """Choose the strongest name-like candidate in the receipt header."""
        header_lines = [
            (index, line)
            for index, line in enumerate(lines)
            if line.line_id not in excluded and line.center_y <= image_height * self.seller_top_fraction
        ]
        address_positions = [
            index for index, line in header_lines if _has_address_hint(line.text)
        ]
        candidates = []
        for index, line in header_lines:
            following_address = any(0 < address_index - index <= 2 for address_index in address_positions)
            score = self._seller_name_score(line, near_address=following_address)
            if score < 2:
                continue
            confidence = line.confidence if line.confidence is not None else -1.0
            candidates.append((score, confidence, -line.center_y, -index, line))

        if not candidates:
            return EntityResult(value=None)
        selected = max(candidates, key=lambda candidate: candidate[:4])[4]
        value = normalize_text(selected.text)
        return EntityResult(value=value or None, evidence_line_ids=(selected.line_id,))
