"""Synthesizing KIE wrapper combining LayoutLMv3 with rule-based fallback."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

from src.kie.model_extractor import LayoutLMv3ModelExtractor
from src.kie.rule_based_extractor import RuleBasedExtractor
from src.utils.schemas import EntityResult, OCRLine

logger = logging.getLogger(__name__)


class KIEExtractor:
    """Run LayoutLMv3 KIE when available, falling back to RuleBasedExtractor on load failure."""

    def __init__(
        self,
        *,
        mode: str = "auto",
        model_dir: str | Path | None = None,
        device: str = "auto",
        use_fp16: bool = True,
        max_length: int = 512,
        stride: int = 128,
        fallback_to_rule: bool = True,
        fallback_extractor: RuleBasedExtractor | None = None,
    ) -> None:
        normalized_mode = str(mode).strip().lower()
        if normalized_mode not in {"auto", "model", "rule"}:
            raise ValueError(f"Unsupported KIE mode: {mode!r} (expected 'auto', 'model', or 'rule')")

        self.mode = normalized_mode
        self.fallback_to_rule = bool(fallback_to_rule)
        self.fallback_extractor = fallback_extractor or RuleBasedExtractor()
        self.model_extractor: LayoutLMv3ModelExtractor | None = None
        self.model_available = False
        self.active_backend = "rule"
        self.fallback_reason: str | None = None

        if self.mode == "rule":
            self.fallback_reason = "KIE mode is configured as 'rule'."
            return

        if model_dir is None:
            reason = "No KIE model_dir was configured."
            self._handle_load_failure(reason)
            return

        try:
            self.model_extractor = LayoutLMv3ModelExtractor(
                model_dir=model_dir,
                device=device,
                use_fp16=use_fp16,
                max_length=max_length,
                stride=stride,
            )
            self.model_available = True
            self.active_backend = "model"
        except Exception as error:
            self._handle_load_failure(str(error), cause=error)

    def _handle_load_failure(self, reason: str, cause: Exception | None = None) -> None:
        if not self.fallback_to_rule:
            raise RuntimeError(f"Failed to load LayoutLMv3 KIE model and fallback_to_rule is disabled: {reason}") from cause
        self.model_extractor = None
        self.model_available = False
        self.active_backend = "rule"
        self.fallback_reason = reason
        logger.warning("LayoutLMv3 KIE unavailable (%s). Falling back to RuleBasedExtractor.", reason)

    def extract(
        self,
        lines: Iterable[OCRLine],
        image_height: int,
        *,
        image_width: int | None = None,
        image_path: str | Path | None = None,
    ) -> dict[str, EntityResult]:
        """Extract SELLER, ADDRESS, TIMESTAMP, and TOTAL_COST using the active backend."""
        if self.active_backend == "model" and self.model_extractor is not None:
            return self.model_extractor.extract(
                lines,
                image_height,
                image_width=image_width,
                image_path=image_path,
            )

        raw_entities = self.fallback_extractor.extract(lines, image_height)
        return {
            name: EntityResult(
                value=entity.value,
                evidence_line_ids=entity.evidence_line_ids,
                confidence=entity.confidence,
                source="rule",
            )
            for name, entity in raw_entities.items()
        }
