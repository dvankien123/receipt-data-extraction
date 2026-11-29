"""LayoutLMv3-based Key Information Extraction for Vietnamese receipts."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from src.kie.post_processing import normalize_text, normalize_timestamp, parse_vnd
from src.utils.schemas import EntityResult, OCRLine

logger = logging.getLogger(__name__)

ENTITY_NAMES = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST")
BIO_LABELS = (
    "O",
    "B-SELLER",
    "I-SELLER",
    "B-ADDRESS",
    "I-ADDRESS",
    "B-TIMESTAMP",
    "I-TIMESTAMP",
    "B-TOTAL_COST",
    "I-TOTAL_COST",
)
LABEL2ID: dict[str, int] = {label: index for index, label in enumerate(BIO_LABELS)}
ID2LABEL: dict[int, str] = {index: label for index, label in enumerate(BIO_LABELS)}


def normalize_bbox(bounds: Sequence[float], image_width: int, image_height: int) -> list[int]:
    """Normalize [x0, y0, x1, y1] pixel bounds to LayoutLMv3 [0, 1000] integer coordinates."""
    width = max(1.0, float(image_width))
    height = max(1.0, float(image_height))
    left, top, right, bottom = (float(coord) for coord in bounds)
    x0 = max(0, min(1000, int(round(1000.0 * left / width))))
    y0 = max(0, min(1000, int(round(1000.0 * top / height))))
    x1 = max(x0, min(1000, int(round(1000.0 * right / width))))
    y1 = max(y0, min(1000, int(round(1000.0 * bottom / height))))
    return [x0, y0, x1, y1]


def _resolve_torch_device(device: str) -> str:
    """Resolve 'auto' or Paddle-style 'gpu:0' strings into a PyTorch device string."""
    import torch

    normalized = str(device).strip().lower()
    if normalized == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if normalized == "gpu":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("gpu:"):
        return f"cuda:{normalized.split(':', 1)[1]}" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested (%s) but unavailable; falling back to CPU.", device)
        return "cpu"
    return normalized


def _load_layoutlmv3_processor(model_dir: Path) -> Any:
    """Load LayoutLMv3Processor with apply_ocr=False and PIL image processor fallback."""
    from transformers import LayoutLMv3Processor, LayoutLMv3TokenizerFast

    try:
        return LayoutLMv3Processor.from_pretrained(str(model_dir), apply_ocr=False)
    except Exception:
        from transformers import LayoutLMv3ImageProcessorPil

        image_processor = LayoutLMv3ImageProcessorPil.from_pretrained(
            str(model_dir), apply_ocr=False
        )
        tokenizer = LayoutLMv3TokenizerFast.from_pretrained(str(model_dir))
        return LayoutLMv3Processor(image_processor=image_processor, tokenizer=tokenizer)


def decode_bio_entities(
    words: Sequence[str],
    line_ids: Sequence[int],
    word_probs: Sequence[Sequence[float]],
    id2label: Mapping[int, str] = ID2LABEL,
) -> dict[str, EntityResult]:
    """Decode word-level BIO probabilities into normalized receipt EntityResult objects."""
    entities = {name: EntityResult(value=None, source="model") for name in ENTITY_NAMES}
    if not words:
        return entities

    spans_by_entity: dict[str, list[dict[str, Any]]] = {name: [] for name in ENTITY_NAMES}
    active_span: dict[str, Any] | None = None

    def flush_active() -> None:
        nonlocal active_span
        if active_span is not None and active_span["label"] in spans_by_entity:
            spans_by_entity[active_span["label"]].append(active_span)
        active_span = None

    for word, line_id, probs in zip(words, line_ids, word_probs):
        if not probs:
            flush_active()
            continue
        best_id = max(range(len(probs)), key=lambda idx: probs[idx])
        tag = id2label.get(best_id, "O")
        score = float(probs[best_id])

        if tag == "O" or "-" not in tag:
            flush_active()
            continue

        prefix, entity_name = tag.split("-", 1)
        if entity_name not in spans_by_entity:
            flush_active()
            continue

        if prefix == "B" or active_span is None or active_span["label"] != entity_name:
            flush_active()
            active_span = {
                "label": entity_name,
                "words": [word],
                "line_ids": [line_id],
                "scores": [score],
            }
        else:
            active_span["words"].append(word)
            active_span["line_ids"].append(line_id)
            active_span["scores"].append(score)

    flush_active()

    for field_name in ("SELLER", "ADDRESS"):
        spans = spans_by_entity[field_name]
        if not spans:
            continue
        joined = normalize_text(" ".join(" ".join(span["words"]) for span in spans))
        if not joined:
            continue
        evidence = tuple(dict.fromkeys(lid for span in spans for lid in span["line_ids"]))
        all_scores = [score for span in spans for score in span["scores"]]
        confidence = sum(all_scores) / len(all_scores) if all_scores else None
        entities[field_name] = EntityResult(
            value=joined,
            evidence_line_ids=evidence,
            confidence=confidence,
            source="model",
        )

    timestamp_candidates: list[tuple[float, str, tuple[int, ...]]] = []
    for span in spans_by_entity["TIMESTAMP"]:
        text = normalize_text(" ".join(span["words"]))
        parsed = normalize_timestamp(text)
        if parsed:
            conf = sum(span["scores"]) / len(span["scores"])
            evidence = tuple(dict.fromkeys(span["line_ids"]))
            timestamp_candidates.append((conf, parsed, evidence))
    if timestamp_candidates:
        _, best_ts, evidence = max(timestamp_candidates, key=lambda item: item[0])
        best_conf = max(item[0] for item in timestamp_candidates)
        entities["TIMESTAMP"] = EntityResult(
            value=best_ts,
            evidence_line_ids=evidence,
            confidence=best_conf,
            source="model",
        )

    total_candidates: list[tuple[float, int, int, tuple[int, ...]]] = []
    for order_idx, span in enumerate(spans_by_entity["TOTAL_COST"]):
        text = normalize_text(" ".join(span["words"]))
        parsed_vnd = parse_vnd(text)
        if parsed_vnd is not None:
            conf = sum(span["scores"]) / len(span["scores"])
            evidence = tuple(dict.fromkeys(span["line_ids"]))
            total_candidates.append((conf, order_idx, parsed_vnd, evidence))
    if total_candidates:
        best_conf, _, best_total, evidence = max(
            total_candidates, key=lambda item: (item[0], item[1])
        )
        entities["TOTAL_COST"] = EntityResult(
            value=best_total,
            evidence_line_ids=evidence,
            confidence=best_conf,
            source="model",
        )

    return entities


class LayoutLMv3ModelExtractor:
    """Run LayoutLMv3 token classification for receipt key information extraction."""

    def __init__(
        self,
        *,
        model_dir: str | Path,
        device: str = "auto",
        use_fp16: bool = True,
        max_length: int = 512,
        stride: int = 128,
    ) -> None:
        resolved_dir = Path(model_dir)
        if not resolved_dir.is_dir():
            raise FileNotFoundError(f"LayoutLMv3 model directory not found: {resolved_dir}")
        if not (resolved_dir / "config.json").is_file():
            raise FileNotFoundError(f"Missing config.json in LayoutLMv3 directory: {resolved_dir}")

        has_safetensors = (resolved_dir / "model.safetensors").is_file() or (
            resolved_dir / "model.safetensors.index.json"
        ).is_file()
        has_pytorch = (resolved_dir / "pytorch_model.bin").is_file() or (
            resolved_dir / "pytorch_model.bin.index.json"
        ).is_file()
        if not (has_safetensors or has_pytorch):
            raise FileNotFoundError(
                f"No model weights (model.safetensors or pytorch_model.bin) found in {resolved_dir}"
            )

        try:
            import torch
            from transformers import LayoutLMv3ForTokenClassification
        except ImportError as error:
            raise RuntimeError(
                "PyTorch and Transformers are required for LayoutLMv3ModelExtractor. "
                "Install torch and transformers from requirements.txt."
            ) from error

        self._torch = torch
        self.model_dir = resolved_dir
        self.device = _resolve_torch_device(device)
        self.use_fp16 = bool(use_fp16) and self.device.startswith("cuda")
        self.max_length = max(32, int(max_length))
        self.stride = max(0, min(int(stride), self.max_length - 16))
        self.weights_format = "safetensors" if has_safetensors else "pytorch"

        metadata_path = resolved_dir / "kie_metadata.json"
        metadata: dict[str, Any] = {}
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {}

        self.processor = _load_layoutlmv3_processor(resolved_dir)
        self.model = LayoutLMv3ForTokenClassification.from_pretrained(str(resolved_dir))
        self.model.to(self.device)
        self.model.eval()

        raw_id2label = getattr(self.model.config, "id2label", None) or ID2LABEL
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}
        self.model_source = str(metadata.get("base_model") or resolved_dir)
        if "classifier_trained" in metadata:
            self.classifier_trained = bool(metadata["classifier_trained"])
        else:
            self.classifier_trained = set(BIO_LABELS).issubset(set(self.id2label.values()))

    @staticmethod
    def _load_receipt_image(
        image_path: str | Path | None,
        image_width: int | None,
        image_height: int,
        lines: Sequence[OCRLine],
    ) -> tuple[Image.Image, int, int]:
        """Load the RGB receipt image or synthesize a blank canvas when omitted."""
        if image_path is not None:
            resolved_path = Path(image_path)
            if resolved_path.is_file():
                with Image.open(resolved_path) as opened:
                    rgb = opened.convert("RGB")
                return rgb, rgb.width, rgb.height

        resolved_height = max(1, int(image_height))
        if image_width is not None and image_width > 0:
            resolved_width = int(image_width)
        elif lines:
            resolved_width = max(1, int(round(max(line.bounds[2] for line in lines))))
        else:
            resolved_width = 1000
        return Image.new("RGB", (resolved_width, resolved_height), color=(255, 255, 255)), resolved_width, resolved_height

    def extract(
        self,
        lines: Iterable[OCRLine],
        image_height: int,
        *,
        image_width: int | None = None,
        image_path: str | Path | None = None,
    ) -> dict[str, EntityResult]:
        """Extract SELLER, ADDRESS, TIMESTAMP, and TOTAL_COST using LayoutLMv3."""
        ordered_lines = list(lines)
        if not ordered_lines:
            return {name: EntityResult(value=None, source="model") for name in ENTITY_NAMES}

        image, width, height = self._load_receipt_image(
            image_path, image_width, image_height, ordered_lines
        )

        words: list[str] = []
        bboxes: list[list[int]] = []
        line_ids: list[int] = []
        for line in ordered_lines:
            line_words = normalize_text(line.text).split()
            if not line_words:
                continue
            norm_box = normalize_bbox(line.bounds, width, height)
            for word in line_words:
                words.append(word)
                bboxes.append(norm_box)
                line_ids.append(line.line_id)

        if not words:
            return {name: EntityResult(value=None, source="model") for name in ENTITY_NAMES}

        encoding = self.processor(
            image,
            text=words,
            boxes=bboxes,
            truncation=True,
            max_length=self.max_length,
            stride=self.stride,
            return_overflowing_tokens=True,
            padding="max_length",
            return_tensors="pt",
        )

        num_chunks = encoding["input_ids"].shape[0]
        num_labels = len(self.id2label)
        word_prob_sums = [[0.0] * num_labels for _ in range(len(words))]
        word_counts = [0] * len(words)

        torch = self._torch
        model_inputs: dict[str, Any] = {}
        for key in ("input_ids", "attention_mask", "bbox", "pixel_values"):
            if key not in encoding:
                continue
            value = encoding[key]
            if isinstance(value, list):
                if not value:
                    continue
                value = torch.stack(
                    [item if isinstance(item, torch.Tensor) else torch.as_tensor(item) for item in value]
                )
            model_inputs[key] = value.to(self.device)

        with torch.no_grad():
            if self.use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = self.model(**model_inputs).logits
            else:
                logits = self.model(**model_inputs).logits
            probs_batch = torch.softmax(logits.float(), dim=-1).cpu().tolist()

        for chunk_idx in range(num_chunks):
            word_ids = encoding.word_ids(batch_index=chunk_idx)
            chunk_probs = probs_batch[chunk_idx]
            seen_words_in_chunk: set[int] = set()
            for token_idx, word_idx in enumerate(word_ids):
                if word_idx is None or word_idx in seen_words_in_chunk:
                    continue
                seen_words_in_chunk.add(word_idx)
                token_probs = chunk_probs[token_idx]
                for label_idx, val in enumerate(token_probs):
                    word_prob_sums[word_idx][label_idx] += val
                word_counts[word_idx] += 1

        averaged_probs: list[list[float]] = []
        for idx in range(len(words)):
            count = word_counts[idx]
            if count > 0:
                averaged_probs.append([val / count for val in word_prob_sums[idx]])
            else:
                averaged_probs.append([])

        return decode_bio_entities(words, line_ids, averaged_probs, id2label=self.id2label)
