"""Orchestrate static-image OCR and receipt key information extraction."""

from __future__ import annotations

from pathlib import Path
import yaml
from PIL import Image

from src.kie.kie_wrapper import KIEExtractor
from src.kie.layout_sorter import sort_reading_order
from src.kie.rule_based_extractor import RuleBasedExtractor
from src.ocr.paddle_engine import PaddleOCREngine
from src.utils.schemas import EntityResult, OCRLine, ReceiptResult


class ReceiptPipeline:
    """Process static receipt images using local PaddleOCR models."""

    def __init__(self, ocr_engine: PaddleOCREngine, extractor: KIEExtractor | RuleBasedExtractor) -> None:
        self.ocr_engine = ocr_engine
        self.extractor = extractor

    @classmethod
    def from_config(cls, config_path: str | Path) -> "ReceiptPipeline":
        """Create the pipeline from a YAML configuration file."""
        config_path = Path(config_path).resolve()
        if not config_path.is_file():
            raise FileNotFoundError(f"Pipeline config not found: {config_path}")
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        project_root = config_path.parent.parent
        ocr_config = config.get("ocr", {})
        kie_config = config.get("kie", {})

        # On Windows, importing paddle before torch can break torch's shm.dll loading.
        if str(kie_config.get("mode", "auto")).strip().lower() != "rule":
            try:
                import torch  # noqa: F401
            except ImportError:
                pass

        def resolve_model_dir(value: str) -> Path:
            model_path = Path(value)
            return model_path if model_path.is_absolute() else project_root / model_path

        engine = PaddleOCREngine(
            language=ocr_config.get("language", "vi"),
            version=ocr_config.get("version", "PP-OCRv6"),
            detection_model_name=ocr_config.get("detection_model_name", "PP-OCRv6_medium_det"),
            detection_model_dir=resolve_model_dir(
                ocr_config.get("detection_model_dir", "weights/detection/PP-OCRv6_medium_det_infer")
            ),
            recognition_model_name=ocr_config.get("recognition_model_name", "PP-OCRv6_medium_rec"),
            recognition_model_dir=resolve_model_dir(
                ocr_config.get("recognition_model_dir", "weights/recognition/PP-OCRv6_medium_rec_infer")
            ),
            device=ocr_config.get("device", "auto"),
            use_document_orientation=bool(ocr_config.get("use_document_orientation", False)),
            use_document_unwarping=bool(ocr_config.get("use_document_unwarping", False)),
            use_textline_orientation=bool(ocr_config.get("use_textline_orientation", False)),
            text_recognition_score_threshold=float(
                ocr_config.get("text_recognition_score_threshold", 0.0)
            ),
        )
        fallback_extractor = RuleBasedExtractor(
            seller_top_fraction=float(kie_config.get("seller_top_fraction", 0.3)),
            address_top_fraction=float(kie_config.get("address_top_fraction", 0.55)),
            total_neighbor_lines=int(kie_config.get("total_neighbor_lines", 2)),
        )
        raw_model_dir = kie_config.get("model_dir")
        model_dir = resolve_model_dir(str(raw_model_dir)) if raw_model_dir else None
        extractor = KIEExtractor(
            mode=str(kie_config.get("mode", "auto")),
            model_dir=model_dir,
            device=str(kie_config.get("device", "auto")),
            use_fp16=bool(kie_config.get("use_fp16", True)),
            max_length=int(kie_config.get("max_length", 512)),
            stride=int(kie_config.get("stride", 128)),
            fallback_to_rule=bool(kie_config.get("fallback_to_rule", True)),
            fallback_extractor=fallback_extractor,
        )
        return cls(engine, extractor)

    @staticmethod
    def _image_size(image_path: str | Path) -> tuple[int, int]:
        """Validate an image and return its width and height."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Receipt image not found: {image_path}")
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                return image.size
        except Exception as error:
            raise ValueError(f"Cannot read receipt image: {image_path}") from error

    def process(self, image_path: str | Path) -> ReceiptResult:
        """Run OCR, reading-order sorting, and KIE for one image."""
        image_path = Path(image_path).resolve()
        image_width, image_height = self._image_size(image_path)
        raw_lines = self.ocr_engine.predict(image_path)
        ordered_lines = sort_reading_order(raw_lines)
        entities = self.extract_entities(
            ordered_lines,
            image_height,
            image_width=image_width,
            image_path=image_path,
        )
        return ReceiptResult(
            image_path=image_path,
            image_width=image_width,
            image_height=image_height,
            raw_lines=tuple(raw_lines),
            ordered_lines=tuple(ordered_lines),
            entities=entities,
        )

    def extract_entities(
        self,
        lines: list[OCRLine],
        image_height: int,
        *,
        image_width: int | None = None,
        image_path: str | Path | None = None,
    ) -> dict[str, EntityResult]:
        """Run the configured KIE extractor on caller-provided ordered lines."""
        if isinstance(self.extractor, KIEExtractor):
            return self.extractor.extract(
                lines,
                image_height,
                image_width=image_width,
                image_path=image_path,
            )
        return self.extractor.extract(lines, image_height)


def load_pipeline(config_path: str | Path = "configs/pipeline.yaml") -> ReceiptPipeline:
    """Convenience factory for a configured pipeline."""
    return ReceiptPipeline.from_config(config_path)
