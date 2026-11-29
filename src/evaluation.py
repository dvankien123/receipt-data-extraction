"""Metrics and command-line evaluation for the receipt extraction pipeline."""

from __future__ import annotations

import argparse
import json
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.data.mcocr import FIELD_NAMES, MCocrSample, load_mcrocr_samples
from src.kie.layout_sorter import sort_reading_order
from src.kie.post_processing import normalize_text
from src.utils.schemas import ReceiptResult


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _comparison_value(field_name: str, value: Any) -> Any:
    """Normalize values consistently before exact-match comparison."""
    if value is None:
        return None
    if field_name in {"SELLER", "ADDRESS"}:
        return normalize_text(str(value)).casefold()
    return value


def compare_with_ground_truth(sample: MCocrSample, result: ReceiptResult) -> list[dict[str, Any]]:
    """Return per-field normalized exact-match results for one receipt."""
    expected = sample.expected_entities()
    rows = []
    for field_name, expected_value in expected.items():
        entity = result.entities[field_name]
        predicted_value = entity.value
        if expected_value is None:
            matched = None
        else:
            matched = _comparison_value(field_name, predicted_value) == _comparison_value(
                field_name, expected_value
            )
        rows.append(
            {
                "field": field_name,
                "expected": expected_value,
                "predicted": predicted_value,
                "exact_match": matched,
                "evidence_line_ids": list(entity.evidence_line_ids),
            }
        )
    return rows


def _safe_ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _binary_scores(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = _safe_ratio(tp, tp + fp)
    recall = _safe_ratio(tp, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _as_polygon(points: Sequence[Sequence[float]]) -> tuple[tuple[float, float], ...]:
    if hasattr(points, "tolist"):
        points = points.tolist()  # type: ignore[assignment,union-attr]
    try:
        polygon = tuple((float(point[0]), float(point[1])) for point in points)
    except (TypeError, ValueError, IndexError):
        return ()
    return polygon if len(polygon) >= 3 else ()


def _signed_polygon_area(polygon: Sequence[tuple[float, float]]) -> float:
    if len(polygon) < 3:
        return 0.0
    return 0.5 * sum(
        polygon[index][0] * polygon[(index + 1) % len(polygon)][1]
        - polygon[(index + 1) % len(polygon)][0] * polygon[index][1]
        for index in range(len(polygon))
    )


def _cross(
    first: tuple[float, float], second: tuple[float, float]
) -> float:
    return first[0] * second[1] - first[1] * second[0]


def _line_intersection(
    start: tuple[float, float],
    end: tuple[float, float],
    clip_start: tuple[float, float],
    clip_end: tuple[float, float],
) -> tuple[float, float]:
    segment = (end[0] - start[0], end[1] - start[1])
    clip_edge = (clip_end[0] - clip_start[0], clip_end[1] - clip_start[1])
    denominator = _cross(segment, clip_edge)
    if abs(denominator) < 1e-12:
        return end
    offset = (clip_start[0] - start[0], clip_start[1] - start[1])
    fraction = _cross(offset, clip_edge) / denominator
    return (start[0] + fraction * segment[0], start[1] + fraction * segment[1])


def _convex_intersection(
    subject: Sequence[tuple[float, float]], clip: Sequence[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Clip a polygon against a convex polygon using Sutherland-Hodgman."""
    if len(subject) < 3 or len(clip) < 3:
        return []
    orientation = 1.0 if _signed_polygon_area(clip) >= 0 else -1.0
    output = list(subject)
    for index, clip_start in enumerate(clip):
        clip_end = clip[(index + 1) % len(clip)]
        input_points = output
        output = []
        if not input_points:
            break
        previous = input_points[-1]

        def inside(point: tuple[float, float]) -> bool:
            edge = (clip_end[0] - clip_start[0], clip_end[1] - clip_start[1])
            offset = (point[0] - clip_start[0], point[1] - clip_start[1])
            return orientation * _cross(edge, offset) >= -1e-9

        previous_inside = inside(previous)
        for current in input_points:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(_line_intersection(previous, current, clip_start, clip_end))
                output.append(current)
            elif previous_inside:
                output.append(_line_intersection(previous, current, clip_start, clip_end))
            previous = current
            previous_inside = current_inside
    return output


def polygon_iou(
    first: Sequence[Sequence[float]], second: Sequence[Sequence[float]]
) -> float:
    """Compute IoU for two simple polygons, including OCR quadrilaterals."""
    polygon_a = _as_polygon(first)
    polygon_b = _as_polygon(second)
    area_a = abs(_signed_polygon_area(polygon_a))
    area_b = abs(_signed_polygon_area(polygon_b))
    if area_a <= 0 or area_b <= 0:
        return 0.0
    intersection = _convex_intersection(polygon_a, polygon_b)
    intersection_area = abs(_signed_polygon_area(intersection))
    union_area = area_a + area_b - intersection_area
    return intersection_area / union_area if union_area > 0 else 0.0


class DetectionMetrics:
    """Accumulate detection precision, recall, and F1 using polygon IoU."""

    def __init__(self, iou_threshold: float = 0.5) -> None:
        if not 0 < iou_threshold <= 1:
            raise ValueError("iou_threshold must be greater than 0 and at most 1")
        self.iou_threshold = float(iou_threshold)
        self.tp = 0
        self.fp = 0
        self.fn = 0

    def update(
        self,
        predicted_polygons: Sequence[Sequence[Sequence[float]]],
        ground_truth_polygons: Sequence[Sequence[Sequence[float]]],
    ) -> None:
        """Add one image's predictions and reference polygons."""
        predictions = [_as_polygon(polygon) for polygon in predicted_polygons]
        references = [_as_polygon(polygon) for polygon in ground_truth_polygons]
        predictions = [polygon for polygon in predictions if polygon]
        references = [polygon for polygon in references if polygon]

        candidates = []
        for prediction_index, prediction in enumerate(predictions):
            for reference_index, reference in enumerate(references):
                overlap = polygon_iou(prediction, reference)
                if overlap >= self.iou_threshold:
                    candidates.append((overlap, prediction_index, reference_index))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))

        matched_predictions: set[int] = set()
        matched_references: set[int] = set()
        for _, prediction_index, reference_index in candidates:
            if prediction_index in matched_predictions or reference_index in matched_references:
                continue
            matched_predictions.add(prediction_index)
            matched_references.add(reference_index)

        matches = len(matched_predictions)
        self.tp += matches
        self.fp += len(predictions) - matches
        self.fn += len(references) - matches

    def compute(self) -> dict[str, float | int]:
        """Return corpus-level micro scores and their counts."""
        return _binary_scores(self.tp, self.fp, self.fn)


def _levenshtein(left: Sequence[Any], right: Sequence[Any]) -> int:
    """Return the Levenshtein edit distance with linear auxiliary memory."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_item in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def _normalize_recognition_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", str(value)).split())


class RecognitionMetrics:
    """Accumulate corpus-level character and word error rates."""

    def __init__(self) -> None:
        self.character_errors = 0
        self.reference_characters = 0
        self.word_errors = 0
        self.reference_words = 0
        self.samples = 0
        self.skipped_empty_references = 0

    def update(self, reference: str, prediction: str) -> None:
        """Add a reference/prediction pair; blank references are not scored."""
        normalized_reference = _normalize_recognition_text(reference)
        normalized_prediction = _normalize_recognition_text(prediction)
        if not normalized_reference:
            self.skipped_empty_references += 1
            return

        reference_words = normalized_reference.split()
        prediction_words = normalized_prediction.split()
        self.character_errors += _levenshtein(normalized_reference, normalized_prediction)
        self.reference_characters += len(normalized_reference)
        self.word_errors += _levenshtein(reference_words, prediction_words)
        self.reference_words += len(reference_words)
        self.samples += 1

    def compute(self) -> dict[str, float | int | None]:
        """Return corpus-level CER/WER and denominators."""
        return {
            "cer": (
                self.character_errors / self.reference_characters
                if self.reference_characters
                else None
            ),
            "wer": (
                self.word_errors / self.reference_words if self.reference_words else None
            ),
            "character_errors": self.character_errors,
            "reference_characters": self.reference_characters,
            "word_errors": self.word_errors,
            "reference_words": self.reference_words,
            "samples": self.samples,
            "skipped_empty_references": self.skipped_empty_references,
        }


def _is_present(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


class KIEMetrics:
    """Accumulate field-level entity precision, recall, F1, and exact match."""

    def __init__(self) -> None:
        self._counts = {
            field_name: {"tp": 0, "fp": 0, "fn": 0, "exact": 0, "labeled": 0}
            for field_name in FIELD_NAMES
        }

    def update(self, sample: MCocrSample, result: ReceiptResult) -> None:
        """Add one receipt's expected and predicted entity fields."""
        expected = sample.expected_entities()
        for field_name in FIELD_NAMES:
            expected_value = expected.get(field_name)
            entity = result.entities.get(field_name)
            predicted_value = entity.value if entity is not None else None
            expected_present = _is_present(expected_value)
            predicted_present = _is_present(predicted_value)
            counts = self._counts[field_name]

            if expected_present:
                counts["labeled"] += 1
                exact_match = _comparison_value(
                    field_name, predicted_value
                ) == _comparison_value(field_name, expected_value)
                if exact_match:
                    counts["tp"] += 1
                    counts["exact"] += 1
                else:
                    counts["fn"] += 1
                    if predicted_present:
                        counts["fp"] += 1
            elif predicted_present:
                counts["fp"] += 1

    def compute(self) -> dict[str, Any]:
        """Return micro scores plus per-field breakdown and exact-match accuracy."""
        totals = {name: 0 for name in ("tp", "fp", "fn", "exact", "labeled")}
        per_field: dict[str, Any] = {}
        for field_name, counts in self._counts.items():
            totals = {name: totals[name] + counts[name] for name in totals}
            scores = _binary_scores(counts["tp"], counts["fp"], counts["fn"])
            scores["exact_match_accuracy"] = (
                counts["exact"] / counts["labeled"] if counts["labeled"] else None
            )
            scores["labeled_fields"] = counts["labeled"]
            per_field[field_name] = scores

        overall = _binary_scores(totals["tp"], totals["fp"], totals["fn"])
        overall["exact_match_accuracy"] = (
            totals["exact"] / totals["labeled"] if totals["labeled"] else None
        )
        overall["labeled_fields"] = totals["labeled"]
        overall["per_field"] = per_field
        return overall


def _resolve_project_path(path: str | Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def _load_split_ids(split_json: Path, split_name: str) -> list[str]:
    if not split_json.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {split_json}. Create it with "
            "`python -m src.data.split_dataset` first."
        )
    try:
        manifest = json.loads(split_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot read split manifest: {split_json}") from error

    if not isinstance(manifest, dict) or not isinstance(manifest.get("splits"), dict):
        raise ValueError(f"Split manifest has an invalid structure: {split_json}")
    split_ids = manifest["splits"].get(split_name)
    if not isinstance(split_ids, list) or any(not isinstance(value, str) for value in split_ids):
        raise ValueError(f"Split manifest has no valid `{split_name}` image ID list")
    if not split_ids:
        raise ValueError(f"Split `{split_name}` is empty in {split_json}")
    return split_ids


def _normalized_id(value: str) -> str:
    return Path(value.replace("\\", "/")).name.casefold()


def _index_files(directory: Path, extensions: set[str]) -> dict[str, Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    return {
        path.name.casefold(): path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.casefold() in extensions
    }


def _read_detection_polygons(label_path: Path) -> list[tuple[tuple[float, float], ...]]:
    polygons = []
    with label_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, start=1):
            line = line.strip().rstrip(",")
            if not line:
                continue
            try:
                coordinates = [float(value.strip()) for value in line.split(",")]
            except ValueError as error:
                raise ValueError(
                    f"Invalid coordinate in {label_path}:{line_number}"
                ) from error
            if len(coordinates) < 6 or len(coordinates) % 2:
                raise ValueError(
                    f"Expected an even number of at least 6 coordinates in "
                    f"{label_path}:{line_number}"
                )
            polygons.append(
                tuple(
                    (coordinates[index], coordinates[index + 1])
                    for index in range(0, len(coordinates), 2)
                )
            )
    return polygons


def _load_detection_items(
    image_dir: Path, label_dir: Path, split_ids: Sequence[str]
) -> list[tuple[str, Path, Path, list[tuple[tuple[float, float], ...]]]]:
    image_index = _index_files(image_dir, {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    label_index = _index_files(label_dir, {".txt"})
    items = []
    for image_id in split_ids:
        normalized = _normalized_id(image_id)
        image_path = image_index.get(normalized)
        label_path = label_index.get(f"{Path(image_id).stem.casefold()}.txt")
        if image_path is None:
            raise FileNotFoundError(f"Detection image not found for split ID: {image_id}")
        if label_path is None:
            raise FileNotFoundError(f"Detection label not found for split ID: {image_id}")
        items.append((image_id, image_path, label_path, _read_detection_polygons(label_path)))
    return items


def _crop_source_and_index(crop_path: Path) -> tuple[str, int]:
    try:
        source_stem, index_text = crop_path.stem.rsplit("_", 1)
        if not index_text.isdigit():
            raise ValueError
        return source_stem.casefold(), int(index_text)
    except ValueError as error:
        raise ValueError(
            f"Recognition crop must use '<receipt-stem>_<index>' naming: {crop_path.name}"
        ) from error


def _load_recognition_items(
    crop_dir: Path, annotation_csv: Path, image_dir: Path, split_ids: Sequence[str]
) -> list[tuple[Path, str]]:
    samples = load_mcrocr_samples(annotation_csv, image_dir)
    transcript_by_stem = {
        Path(sample.img_id).stem.casefold(): [annotation.text for annotation in sample.annotations]
        for sample in samples
    }
    selected_stems = {Path(image_id).stem.casefold() for image_id in split_ids}
    resolved_crop_dir = crop_dir / "images" if (crop_dir / "images").is_dir() else crop_dir
    crop_index = _index_files(resolved_crop_dir, {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"})
    items = []
    for crop_path in sorted(crop_index.values(), key=lambda path: path.name.casefold()):
        source_stem, transcript_index = _crop_source_and_index(crop_path)
        if source_stem not in selected_stems:
            continue
        transcripts = transcript_by_stem.get(source_stem)
        if transcripts is None:
            raise ValueError(f"No annotation row found for recognition crop: {crop_path.name}")
        if transcript_index >= len(transcripts):
            raise ValueError(f"No transcript at index {transcript_index} for {crop_path.name}")
        items.append((crop_path, transcripts[transcript_index]))
    if not items:
        raise ValueError(f"No recognition crops found in split for {crop_dir}")
    return items


def _load_kie_samples(csv_path: Path, image_dir: Path, split_ids: Sequence[str]) -> list[MCocrSample]:
    samples = load_mcrocr_samples(csv_path, image_dir)
    selected = {_normalized_id(image_id) for image_id in split_ids}
    by_id = {_normalized_id(sample.img_id): sample for sample in samples}
    missing = selected.difference(by_id)
    if missing:
        raise ValueError(
            f"KIE CSV is missing {len(missing)} IDs from the selected split; "
            f"first missing ID: {sorted(missing)[0]}"
        )
    result = [by_id[_normalized_id(image_id)] for image_id in split_ids]
    for sample in result:
        if not sample.image_path.is_file():
            raise FileNotFoundError(f"KIE image not found: {sample.image_path}")
    return result


def _make_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate receipt detection, recognition, and KIE metrics."
    )
    parser.add_argument("--detection", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recognition", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kie", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--split", choices=("train", "val"), default="val")
    parser.add_argument("--split-json", default="data/split/mcocr_split.json")
    parser.add_argument("--config", default="configs/pipeline.yaml")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--detection-image-dir", default="data/text_detector/imgs")
    parser.add_argument("--detection-label-dir", default="data/text_detector/txt")
    parser.add_argument("--recognition-crop-dir", default="data/text_recognition_mcocr_data")
    parser.add_argument("--recognition-csv", default="data/mcocr_train_df.csv")
    parser.add_argument("--recognition-source-image-dir", default="data/train_images")
    parser.add_argument("--kie-image-dir", default="data/kie_data/images")
    parser.add_argument("--kie-csv", default="data/mcocr_train_df.csv")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Run selected task metrics on the chosen manifest split."""
    parser = _make_argument_parser()
    args = parser.parse_args(argv)
    if not (args.detection or args.recognition or args.kie):
        parser.error("Enable at least one task with --detection, --recognition, or --kie")
    if not 0 < args.iou_threshold <= 1:
        parser.error("--iou-threshold must be greater than 0 and at most 1")

    split_json = _resolve_project_path(args.split_json)
    split_ids = _load_split_ids(split_json, args.split)
    detection_items = (
        _load_detection_items(
            _resolve_project_path(args.detection_image_dir),
            _resolve_project_path(args.detection_label_dir),
            split_ids,
        )
        if args.detection
        else []
    )
    recognition_items = (
        _load_recognition_items(
            _resolve_project_path(args.recognition_crop_dir),
            _resolve_project_path(args.recognition_csv),
            _resolve_project_path(args.recognition_source_image_dir),
            split_ids,
        )
        if args.recognition
        else []
    )
    kie_samples = (
        _load_kie_samples(
            _resolve_project_path(args.kie_csv),
            _resolve_project_path(args.kie_image_dir),
            split_ids,
        )
        if args.kie
        else []
    )

    # Import lazily so metric classes remain usable without loading PaddleOCR.
    from src.pipeline.receipt_pipeline import load_pipeline

    pipeline = load_pipeline(_resolve_project_path(args.config))
    result_cache: dict[Path, ReceiptResult] = {}

    def process_receipt(image_path: Path) -> ReceiptResult:
        resolved = image_path.resolve()
        if resolved not in result_cache:
            result_cache[resolved] = pipeline.process(resolved)
        return result_cache[resolved]

    reports: dict[str, Any] = {}
    if args.detection:
        detection_metrics = DetectionMetrics(args.iou_threshold)
        for _, image_path, _, ground_truth in detection_items:
            result = process_receipt(image_path)
            predicted = [line.polygon for line in result.raw_lines]
            detection_metrics.update(predicted, ground_truth)
        reports["detection"] = detection_metrics.compute()

    if args.recognition:
        recognition_metrics = RecognitionMetrics()
        for crop_path, reference in recognition_items:
            lines = sort_reading_order(pipeline.ocr_engine.predict(crop_path))
            prediction = " ".join(line.text for line in lines)
            recognition_metrics.update(reference, prediction)
        reports["recognition"] = recognition_metrics.compute()

    if args.kie:
        kie_metrics = KIEMetrics()
        for sample in kie_samples:
            kie_metrics.update(sample, process_receipt(sample.image_path))
        reports["kie"] = kie_metrics.compute()

    print(f"Split: {args.split} ({len(split_ids)} receipts) — {split_json}")
    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
