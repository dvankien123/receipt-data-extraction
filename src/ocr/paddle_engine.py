"""PaddleOCR adapter that returns stable OCRLine objects."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import re
from typing import Any

from src.utils.schemas import OCRLine


class PaddleOCREngine:
    """Wrap PaddleOCR's Vietnamese detector and recognizer as one engine."""

    def __init__(
        self,
        *,
        language: str,
        version: str,
        detection_model_name: str,
        detection_model_dir: str | Path,
        recognition_model_name: str,
        recognition_model_dir: str | Path,
        device: str = "auto",
        use_document_orientation: bool = False,
        use_document_unwarping: bool = False,
        use_textline_orientation: bool = False,
        text_recognition_score_threshold: float = 0.0,
    ) -> None:
        detection_model_dir = Path(detection_model_dir)
        recognition_model_dir = Path(recognition_model_dir)
        for model_dir in (detection_model_dir, recognition_model_dir):
            if not model_dir.is_dir():
                raise FileNotFoundError(
                    f"PaddleOCR model directory not found: {model_dir}. "
                    "Run `python scripts/download_weights.py` from the repository root."
                )

        try:
            import paddle
            from paddle import is_compiled_with_cuda
            from paddleocr import PaddleOCR
        except ImportError as error:
            raise RuntimeError(
                "PaddleOCR is not installed. Install the dependencies in "
                "requirements.txt and a compatible PaddlePaddle wheel."
            ) from error

        paddle_version = getattr(paddle, "__version__", "unknown")
        version_match = re.match(r"^\s*(\d+)\.(\d+)\.(\d+)", str(paddle_version))
        paddle_version_tuple = (
            tuple(int(part) for part in version_match.groups())
            if version_match
            else (0, 0, 0)
        )
        paddle_major_version = paddle_version_tuple[0]

        if paddle_major_version < 3:
            raise RuntimeError(
                "PaddleOCR 3.x requires PaddlePaddle 3.0 or newer, but the active "
                f"environment has PaddlePaddle {paddle_version}. Install a compatible "
                "PaddlePaddle 3.x CPU or GPU wheel in this environment and restart the "
                "notebook kernel. See https://www.paddleocr.ai/latest/en/quick_start.html."
            )

        if version == "PP-OCRv6" and paddle_version_tuple < (3, 1, 0):
            raise RuntimeError(
                "PP-OCRv6_medium_rec requires PaddlePaddle 3.1.0 or newer. "
                f"The active environment has PaddlePaddle {paddle_version}; PaddlePaddle "
                "3.0.0 fails while loading this model with a low-level PIR 'strides' error. "
                "Install a platform/CUDA-compatible PaddlePaddle >=3.1.0 wheel in the "
                "same Jupyter environment (for example, `%pip install --upgrade "
                "\"paddlepaddle-gpu>=3.1.0,<4\"`), then restart the kernel. See "
                "https://www.paddlepaddle.org.cn/install/quick."
            )

        analysis_config = getattr(getattr(paddle, "inference", None), "Config", None)
        if analysis_config is not None and not hasattr(analysis_config, "set_optimization_level"):
            raise RuntimeError(
                "The active PaddlePaddle wheel does not expose "
                "AnalysisConfig.set_optimization_level, which the PaddleOCR/PaddleX "
                f"inference runtime requires (PaddlePaddle {paddle_version}). Reinstall "
                "a compatible official PaddlePaddle 3.x wheel in this environment and "
                "restart the notebook kernel."
            )

        resolved_device = device
        if device == "auto":
            try:
                import paddle

                gpu_available = is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
            except Exception:
                gpu_available = False
            resolved_device = "gpu:0" if gpu_available else "cpu"

        self.device = resolved_device
        self._pipeline = PaddleOCR(
            lang=language,
            ocr_version=version,
            text_detection_model_name=detection_model_name,
            text_detection_model_dir=str(detection_model_dir),
            text_recognition_model_name=recognition_model_name,
            text_recognition_model_dir=str(recognition_model_dir),
            use_doc_orientation_classify=use_document_orientation,
            use_doc_unwarping=use_document_unwarping,
            use_textline_orientation=use_textline_orientation,
            text_rec_score_thresh=text_recognition_score_threshold,
            device=resolved_device,
        )

    def predict(self, image_path: str | Path) -> list[OCRLine]:
        """Run detection and recognition on one image path."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Receipt image not found: {image_path}")

        results = self._pipeline.predict(str(image_path))
        lines: list[OCRLine] = []
        for result in results:
            payload = self._result_payload(result)
            polygons = self._as_list(payload.get("rec_polys"))
            if not polygons:
                polygons = self._as_list(payload.get("dt_polys"))
            texts = self._as_list(payload.get("rec_texts"))
            scores = self._as_list(payload.get("rec_scores"))
            count = min(len(polygons), len(texts))

            for index in range(count):
                polygon = self._normalize_polygon(polygons[index])
                text = str(texts[index]).strip()
                if len(polygon) < 3 or not text:
                    continue
                confidence = self._optional_float(scores[index]) if index < len(scores) else None
                lines.append(
                    OCRLine(
                        line_id=len(lines),
                        polygon=polygon,
                        text=text,
                        confidence=confidence,
                    )
                )
        return lines

    @staticmethod
    def _result_payload(result: Any) -> Mapping[str, Any]:
        """Unwrap PaddleOCR result objects and dictionary variants."""
        payload = result if isinstance(result, Mapping) else getattr(result, "json", None)
        if callable(payload):
            payload = payload()
        if isinstance(payload, Mapping) and isinstance(payload.get("res"), Mapping):
            payload = payload["res"]
        if not isinstance(payload, Mapping):
            raise TypeError(f"Unsupported PaddleOCR result type: {type(result).__name__}")
        return payload

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        """Convert NumPy arrays and other sequence-like values to Python lists."""
        if value is None:
            return []
        if hasattr(value, "tolist"):
            value = value.tolist()
        return list(value)

    @staticmethod
    def _normalize_polygon(value: Any) -> tuple[tuple[float, float], ...]:
        """Convert a model polygon to immutable float coordinate pairs."""
        if hasattr(value, "tolist"):
            value = value.tolist()
        try:
            return tuple((float(point[0]), float(point[1])) for point in value)
        except (TypeError, ValueError, IndexError):
            return ()

    @staticmethod
    def _optional_float(value: Any) -> float | None:
        """Convert a model score to float when possible."""
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
