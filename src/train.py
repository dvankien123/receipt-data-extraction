"""Unified single-model fine-tuning CLI for PP-OCR det, PP-OCR rec, and LayoutLMv3 KIE."""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import yaml
from PIL import Image

from src.data.mcocr import prepare_all
from src.evaluation import KIEMetrics
from src.kie.model_extractor import (
    BIO_LABELS,
    ID2LABEL,
    LABEL2ID,
    decode_bio_entities,
)
from src.utils.schemas import ReceiptResult

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_pipeline_yaml(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _resolve_paddle_device(device: str) -> str:
    import paddle

    normalized = str(device).strip().lower()
    if normalized == "auto":
        has_gpu = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
        return "gpu:0" if has_gpu else "cpu"
    if normalized == "cuda":
        return "gpu:0"
    if normalized.startswith("cuda:"):
        return f"gpu:{normalized.split(':', 1)[1]}"
    return normalized


def _resolve_torch_device(device: str) -> str:
    import torch

    normalized = str(device).strip().lower()
    if normalized == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if normalized == "gpu":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("gpu:"):
        return f"cuda:{normalized.split(':', 1)[1]}" if torch.cuda.is_available() else "cpu"
    return normalized


def _find_exported_inference_dir(output_dir: Path) -> Path | None:
    candidates = [
        output_dir / "best_accuracy" / "inference",
        output_dir / "best_model" / "inference",
        output_dir / "export",
        output_dir / "inference",
    ]
    for candidate in candidates:
        if (candidate / "inference.json").is_file() or (candidate / "inference.pdmodel").is_file():
            return candidate
    return None


def _train_ppocr(
    task: Literal["det", "rec"],
    args: argparse.Namespace,
    pipeline_cfg: dict[str, Any],
) -> None:
    """Fine-tune PP-OCRv6 detection or recognition using PaddleX."""
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(PROJECT_ROOT / ".cache" / "paddlex"))
    os.environ.setdefault("PADDLE_OCR_BASE_DIR", str(PROJECT_ROOT / ".cache" / "paddleocr"))

    import paddlex
    from paddlex.modules import build_exportor, build_trainer
    from paddlex.repo_manager.core import _GlobalContext
    from paddlex.utils.config import get_config

    ocr_cfg = pipeline_cfg.get("ocr", {})
    if task == "det":
        model_name = str(ocr_cfg.get("detection_model_name", "PP-OCRv6_medium_det"))
        default_sub_dir = "det"
        default_output = PROJECT_ROOT / "outputs" / "train_ppocr_det"
        default_export = PROJECT_ROOT / "weights" / "detection" / f"{model_name}_finetuned_infer"
        module_cfg_rel = Path("configs") / "modules" / "text_detection" / f"{model_name}.yaml"
        required_files = ("train.txt", "val.txt")
        default_epochs = 30
        default_batch_size = 8
        default_lr = 0.0005
    else:
        model_name = str(ocr_cfg.get("recognition_model_name", "PP-OCRv6_medium_rec"))
        default_sub_dir = "rec"
        default_output = PROJECT_ROOT / "outputs" / "train_ppocr_rec"
        default_export = PROJECT_ROOT / "weights" / "recognition" / f"{model_name}_finetuned_infer"
        module_cfg_rel = Path("configs") / "modules" / "text_recognition" / f"{model_name}.yaml"
        required_files = ("train.txt", "val.txt", "dict.txt")
        default_epochs = 20
        default_batch_size = 32
        default_lr = 0.0005

    dataset_dir = _resolve_project_path(args.data_dir) / default_sub_dir
    if args.prepare_data or not all((dataset_dir / name).is_file() for name in required_files):
        if args.prepare_data:
            prepare_all(project_root=PROJECT_ROOT)
        missing = [name for name in required_files if not (dataset_dir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Prepared {task} dataset files missing in {dataset_dir}: {missing}. "
                "Run `python -m src.data.mcocr` or pass `--prepare-data`."
            )

    paddleocr_repo = _GlobalContext.build_repo_instance("PaddleOCR")
    if not paddleocr_repo.check_installation():
        raise RuntimeError(
            "PaddleX's PaddleOCR training plugin is not installed. "
            "Run `paddlex --install PaddleOCR` in the active environment before fine-tuning PP-OCR."
        )

    paddlex_cfg_path = Path(paddlex.__file__).resolve().parent / module_cfg_rel
    if not paddlex_cfg_path.is_file():
        raise FileNotFoundError(f"PaddleX config not found for {model_name}: {paddlex_cfg_path}")

    output_dir = _resolve_project_path(args.output_dir) if args.output_dir else default_output
    export_dir = (
        _resolve_project_path(args.export_infer_dir) if args.export_infer_dir else default_export
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_paddle_device(args.device if args.device != "auto" else ocr_cfg.get("device", "auto"))
    epochs = args.epochs if args.epochs is not None else default_epochs
    batch_size = args.batch_size if args.batch_size is not None else default_batch_size
    lr = args.lr if args.lr is not None else default_lr

    cfg = get_config(str(paddlex_cfg_path))
    cfg.Global.mode = "train"
    cfg.Global.dataset_dir = str(dataset_dir)
    cfg.Global.output = str(output_dir)
    cfg.Global.device = device
    cfg.Global.export_with_pir = True
    cfg.Train.epochs_iters = int(epochs)
    cfg.Train.batch_size = int(batch_size)
    cfg.Train.learning_rate = float(lr)
    cfg.Train.amp = args.amp
    if args.pretrain_weights:
        cfg.Train.pretrain_weight_path = str(_resolve_project_path(args.pretrain_weights))
    if args.resume_from:
        cfg.Train.resume_path = str(_resolve_project_path(args.resume_from))

    logger.info(
        "Starting %s fine-tuning (%s): epochs=%d, batch_size=%d, lr=%g, device=%s",
        task,
        model_name,
        epochs,
        batch_size,
        lr,
        device,
    )
    trainer = build_trainer(cfg)
    if hasattr(trainer.pdx_config, "update_num_workers"):
        trainer.pdx_config.update_num_workers(int(args.num_workers))
    trainer.train()

    exported_dir = _find_exported_inference_dir(output_dir)
    if exported_dir is None:
        best_pdparams = output_dir / "best_accuracy" / "best_accuracy.pdparams"
        if best_pdparams.is_file():
            cfg.Global.mode = "export"
            cfg.Export.weight_path = str(best_pdparams)
            build_exportor(cfg).export()
            exported_dir = _find_exported_inference_dir(output_dir)

    if exported_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        for item in exported_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, export_dir / item.name)
        logger.info("Exported %s inference model to %s", model_name, export_dir)
    else:
        logger.warning(
            "Training finished in %s, but no exported inference directory was found.", output_dir
        )


def _load_kie_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        raise FileNotFoundError(
            f"Prepared KIE manifest not found: {jsonl_path}. "
            "Run `python -m src.data.mcocr` or pass `--prepare-data`."
        )
    records: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        raise ValueError(f"KIE manifest is empty: {jsonl_path}")
    return records


def _load_layoutlmv3_processor_for_train(model_name_or_path: str) -> Any:
    from transformers import LayoutLMv3Processor, LayoutLMv3TokenizerFast

    try:
        return LayoutLMv3Processor.from_pretrained(model_name_or_path, apply_ocr=False)
    except Exception:
        from transformers import LayoutLMv3ImageProcessorPil

        image_processor = LayoutLMv3ImageProcessorPil.from_pretrained(
            model_name_or_path, apply_ocr=False
        )
        tokenizer = LayoutLMv3TokenizerFast.from_pretrained(model_name_or_path)
        return LayoutLMv3Processor(image_processor=image_processor, tokenizer=tokenizer)


def _encode_kie_documents(
    records: Sequence[dict[str, Any]],
    *,
    kie_data_dir: Path,
    processor: Any,
    max_length: int,
    stride: int,
) -> tuple[list[dict[str, Any]], list[list[int]]]:
    """Encode KIE JSONL records into sliding-window LayoutLMv3 chunks."""
    chunks: list[dict[str, Any]] = []
    doc_to_chunks: list[list[int]] = []

    for doc_idx, rec in enumerate(records):
        img_path = (kie_data_dir / rec["image_path"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"KIE training image not found: {img_path}")
        with Image.open(img_path) as opened:
            image = opened.convert("RGB")

        words: list[str] = rec["words"]
        bboxes: list[list[int]] = rec["bboxes"]
        doc_labels: list[int] = rec["labels"]

        encoding = processor(
            image,
            text=words,
            boxes=bboxes,
            truncation=True,
            max_length=max_length,
            stride=stride,
            return_overflowing_tokens=True,
            padding="max_length",
            return_tensors="pt",
        )

        chunk_indices: list[int] = []
        num_chunks = encoding["input_ids"].shape[0]
        for chunk_idx in range(num_chunks):
            word_ids = encoding.word_ids(batch_index=chunk_idx)
            aligned_labels: list[int] = []
            prev_word_idx: int | None = None
            for word_idx in word_ids:
                if word_idx is None:
                    aligned_labels.append(-100)
                elif word_idx != prev_word_idx:
                    aligned_labels.append(int(doc_labels[word_idx]))
                else:
                    aligned_labels.append(-100)
                prev_word_idx = word_idx

            chunks.append(
                {
                    "doc_idx": doc_idx,
                    "input_ids": encoding["input_ids"][chunk_idx],
                    "attention_mask": encoding["attention_mask"][chunk_idx],
                    "bbox": encoding["bbox"][chunk_idx],
                    "pixel_values": encoding["pixel_values"][chunk_idx],
                    "labels": aligned_labels,
                    "word_ids": word_ids,
                }
            )
            chunk_indices.append(len(chunks) - 1)
        doc_to_chunks.append(chunk_indices)

    return chunks, doc_to_chunks


def _collate_kie_batch(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    import torch

    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "bbox": torch.stack([item["bbox"] for item in batch]),
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "labels": torch.tensor([item["labels"] for item in batch], dtype=torch.long),
    }


def _evaluate_layoutlmv3(
    *,
    model: Any,
    val_records: Sequence[dict[str, Any]],
    val_chunks: Sequence[dict[str, Any]],
    doc_to_chunks: Sequence[Sequence[int]],
    device: str,
    use_fp16: bool,
    batch_size: int,
) -> tuple[float, dict[str, Any]]:
    """Compute validation loss and receipt-level KIEMetrics F1."""
    import torch
    from torch.utils.data import DataLoader

    model.eval()
    loader = DataLoader(
        list(val_chunks),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_collate_kie_batch,
    )

    total_loss = 0.0
    total_steps = 0
    chunk_probs_list: list[list[list[float]]] = []

    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)
            total_loss += float(outputs.loss.item())
            total_steps += 1
            probs = torch.softmax(outputs.logits.float(), dim=-1).cpu().tolist()
            chunk_probs_list.extend(probs)

    metrics = KIEMetrics()
    num_labels = len(BIO_LABELS)
    for doc_idx, rec in enumerate(val_records):
        words = rec["words"]
        line_ids = rec["line_ids"]
        word_prob_sums = [[0.0] * num_labels for _ in range(len(words))]
        word_counts = [0] * len(words)

        for chunk_idx in doc_to_chunks[doc_idx]:
            chunk_probs = chunk_probs_list[chunk_idx]
            word_ids = val_chunks[chunk_idx]["word_ids"]
            seen_in_chunk: set[int] = set()
            for token_idx, word_idx in enumerate(word_ids):
                if word_idx is None or word_idx in seen_in_chunk:
                    continue
                seen_in_chunk.add(word_idx)
                for label_idx, val in enumerate(chunk_probs[token_idx]):
                    word_prob_sums[word_idx][label_idx] += val
                word_counts[word_idx] += 1

        averaged_probs = [
            [val / word_counts[i] for val in word_prob_sums[i]] if word_counts[i] > 0 else []
            for i in range(len(words))
        ]
        entities = decode_bio_entities(words, line_ids, averaged_probs, id2label=ID2LABEL)
        sample_stub = SimpleNamespace(expected_entities=lambda expected=rec.get("expected_entities", {}): expected)
        result_stub = ReceiptResult(
            image_path=Path(rec["image_path"]),
            image_width=int(rec["image_width"]),
            image_height=int(rec["image_height"]),
            raw_lines=(),
            ordered_lines=(),
            entities=entities,
        )
        metrics.update(sample_stub, result_stub)  # type: ignore[arg-type]

    avg_loss = total_loss / max(1, total_steps)
    return avg_loss, metrics.compute()


def _train_layoutlmv3(args: argparse.Namespace, pipeline_cfg: dict[str, Any]) -> None:
    """Fine-tune LayoutLMv3ForTokenClassification on prepared MC-OCR KIE JSONL manifests."""
    try:
        import torch
        from torch.utils.data import DataLoader
        from transformers import LayoutLMv3ForTokenClassification, get_linear_schedule_with_warmup
    except ImportError as error:
        raise RuntimeError(
            "PyTorch and Transformers are required to fine-tune LayoutLMv3. "
            "Install torch and transformers from requirements.txt."
        ) from error

    kie_cfg = pipeline_cfg.get("kie", {})
    kie_data_dir = _resolve_project_path(args.data_dir) / "kie"
    if args.prepare_data or not (
        (kie_data_dir / "train.jsonl").is_file() and (kie_data_dir / "val.jsonl").is_file()
    ):
        if args.prepare_data:
            prepare_all(project_root=PROJECT_ROOT)

    train_records = _load_kie_jsonl(kie_data_dir / "train.jsonl")
    val_records = _load_kie_jsonl(kie_data_dir / "val.jsonl")

    base_model = args.resume_from or args.kie_base_model
    device = _resolve_torch_device(args.device if args.device != "auto" else kie_cfg.get("device", "auto"))
    use_fp16 = bool(args.fp16) and device.startswith("cuda")
    max_length = int(args.max_length or kie_cfg.get("max_length", 512))
    stride = int(args.stride if args.stride is not None else kie_cfg.get("stride", 128))
    epochs = int(args.epochs if args.epochs is not None else 15)
    batch_size = int(args.batch_size if args.batch_size is not None else 4)
    lr = float(args.lr if args.lr is not None else 5e-5)
    grad_accum = max(1, int(args.grad_accum_steps))

    default_out = PROJECT_ROOT / "weights" / "kie" / "layoutlmv3_mcocr"
    output_dir = _resolve_project_path(args.output_dir) if args.output_dir else default_out
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "Loading LayoutLMv3 (%s) on %s (fp16=%s, max_length=%d, stride=%d)",
        base_model,
        device,
        use_fp16,
        max_length,
        stride,
    )
    processor = _load_layoutlmv3_processor_for_train(str(base_model))
    model = LayoutLMv3ForTokenClassification.from_pretrained(
        str(base_model),
        num_labels=len(BIO_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    train_chunks, _ = _encode_kie_documents(
        train_records,
        kie_data_dir=kie_data_dir,
        processor=processor,
        max_length=max_length,
        stride=stride,
    )
    val_chunks, val_doc_to_chunks = _encode_kie_documents(
        val_records,
        kie_data_dir=kie_data_dir,
        processor=processor,
        max_length=max_length,
        stride=stride,
    )

    train_loader = DataLoader(
        train_chunks,
        batch_size=batch_size,
        shuffle=True,
        num_workers=max(0, int(args.num_workers)),
        collate_fn=_collate_kie_batch,
    )

    no_decay = ("bias", "LayerNorm.weight")
    grouped_params = [
        {
            "params": [
                param
                for name, param in model.named_parameters()
                if not any(nd in name for nd in no_decay)
            ],
            "weight_decay": float(args.weight_decay),
        },
        {
            "params": [
                param
                for name, param in model.named_parameters()
                if any(nd in name for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(grouped_params, lr=lr)
    steps_per_epoch = max(1, (len(train_loader) + grad_accum - 1) // grad_accum)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(total_steps * float(args.warmup_ratio))
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            inputs = {k: v.to(device) for k, v in batch.items()}
            if use_fp16:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    loss = model(**inputs).loss / grad_accum
            else:
                loss = model(**inputs).loss / grad_accum

            scaler.scale(loss).backward()
            running_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()

        train_loss = running_loss / max(1, len(train_loader))
        val_loss, kie_report = _evaluate_layoutlmv3(
            model=model,
            val_records=val_records,
            val_chunks=val_chunks,
            doc_to_chunks=val_doc_to_chunks,
            device=device,
            use_fp16=use_fp16,
            batch_size=batch_size,
        )
        val_f1 = float(kie_report.get("f1", 0.0))
        logger.info(
            "Epoch %d/%d - train_loss=%.4f, val_loss=%.4f, val_kie_f1=%.4f (P=%.4f, R=%.4f)",
            epoch,
            epochs,
            train_loss,
            val_loss,
            val_f1,
            float(kie_report.get("precision", 0.0)),
            float(kie_report.get("recall", 0.0)),
        )

        is_better = val_f1 > best_f1 or (val_f1 == best_f1 and val_loss < best_val_loss)
        if is_better:
            best_f1 = val_f1
            best_val_loss = val_loss
            best_epoch = epoch
            model.save_pretrained(str(output_dir), safe_serialization=True)
            processor.save_pretrained(str(output_dir))
            metadata = {
                "model_type": "layoutlmv3",
                "base_model": str(args.kie_base_model),
                "classifier_trained": True,
                "best_epoch": best_epoch,
                "best_val_kie_f1": best_f1,
                "best_val_loss": best_val_loss,
                "max_length": max_length,
                "stride": stride,
                "bio_labels": list(BIO_LABELS),
            }
            (output_dir / "kie_metadata.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            logger.info("Saved best LayoutLMv3 checkpoint to %s (val_kie_f1=%.4f)", output_dir, best_f1)

    logger.info(
        "LayoutLMv3 training complete. Best epoch=%d, best_val_kie_f1=%.4f, output=%s",
        best_epoch,
        best_f1,
        output_dir,
    )


def _make_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune a single model (det, rec, or kie) on the MC-OCR dataset."
    )
    parser.add_argument(
        "--model",
        choices=("det", "rec", "kie"),
        required=True,
        help="Target model to fine-tune (exactly one per run): det, rec, or kie.",
    )
    parser.add_argument("--config", default="configs/pipeline.yaml", help="Pipeline YAML config path.")
    parser.add_argument("--data-dir", default="data/prepared", help="Prepared dataset root directory.")
    parser.add_argument(
        "--prepare-data",
        action="store_true",
        help="Run MC-OCR dataset preparation before training if needed.",
    )
    parser.add_argument("--output-dir", default=None, help="Output directory for checkpoints/logs.")
    parser.add_argument(
        "--export-infer-dir",
        default=None,
        help="Directory for exported PaddleOCR inference model (det/rec only).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate.")
    parser.add_argument("--device", default="auto", help="Training device: auto, cpu, gpu:0, or cuda:0.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--resume-from", default=None, help="Checkpoint path/dir to resume from.")
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader worker processes.")

    # PP-OCR specific options
    parser.add_argument("--pretrain-weights", default=None, help="Pretrained .pdparams path (det/rec).")
    parser.add_argument("--amp", choices=("OFF", "O1", "O2"), default="OFF", help="PaddleX AMP mode.")

    # LayoutLMv3 KIE specific options
    parser.add_argument(
        "--kie-base-model",
        default="microsoft/layoutlmv3-base",
        help="HuggingFace model ID or local path for LayoutLMv3 initialization.",
    )
    parser.add_argument("--max-length", type=int, default=512, help="Max token length for LayoutLMv3.")
    parser.add_argument("--stride", type=int, default=128, help="Sliding-window stride for LayoutLMv3.")
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mixed precision (FP16) on CUDA for LayoutLMv3.",
    )
    parser.add_argument("--grad-accum-steps", type=int, default=1, help="Gradient accumulation steps.")
    parser.add_argument("--warmup-ratio", type=float, default=0.1, help="LR warmup ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments and fine-tune the selected single model."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = _make_argument_parser()
    args = parser.parse_args(argv)
    _set_seed(int(args.seed))

    pipeline_cfg = _load_pipeline_yaml(_resolve_project_path(args.config))
    if args.model in {"det", "rec"}:
        _train_ppocr(args.model, args, pipeline_cfg)  # type: ignore[arg-type]
    elif args.model == "kie":
        _train_layoutlmv3(args, pipeline_cfg)
    else:
        parser.error(f"Unsupported model: {args.model}")


if __name__ == "__main__":
    main()
