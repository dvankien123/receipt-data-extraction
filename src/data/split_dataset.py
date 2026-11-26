"""Create reproducible receipt-level train/validation manifests."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = PROJECT_ROOT / "data" / "mcocr_train_df.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "split" / "mcocr_split.json"


def _project_relative(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def _stable_key(image_id: str, seed: int) -> tuple[bytes, str]:
    """Return a seeded, platform-independent pseudo-random ordering key."""
    digest = hashlib.sha256(f"{seed}:{image_id}".encode("utf-8")).digest()
    return digest, image_id


def create_split(
    csv_path: str | Path = DEFAULT_CSV,
    output_path: str | Path = DEFAULT_OUTPUT,
    *,
    validation_ratio: float = 0.2,
    seed: int = 42,
) -> dict[str, object]:
    """Create and write a deterministic split using source receipt IDs.

    The split lists image IDs rather than physical crop files. All crops, text
    boxes, and KIE fields derived from one receipt therefore share a partition.
    """
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be greater than 0 and less than 1")

    csv_path = Path(csv_path)
    output_path = Path(output_path)
    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    if not csv_path.is_file():
        raise FileNotFoundError(f"MC-OCR CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "img_id" not in reader.fieldnames:
            raise ValueError(f"MC-OCR CSV must contain an img_id column: {csv_path}")
        image_ids = []
        for row_number, row in enumerate(reader, start=2):
            image_id = str(row.get("img_id", "")).strip()
            if not image_id:
                raise ValueError(f"Missing img_id at CSV row {row_number}: {csv_path}")
            image_ids.append(image_id)

    if len(image_ids) < 2:
        raise ValueError("At least two receipt IDs are required to create a split")
    if len(set(image_ids)) != len(image_ids):
        raise ValueError(f"Duplicate img_id values found in {csv_path}")

    ordered_ids = sorted(image_ids, key=lambda image_id: _stable_key(image_id, seed))
    validation_count = int(round(len(ordered_ids) * validation_ratio))
    validation_count = min(max(validation_count, 1), len(ordered_ids) - 1)
    validation_ids = sorted(ordered_ids[:validation_count])
    train_ids = sorted(ordered_ids[validation_count:])

    manifest: dict[str, object] = {
        "version": 1,
        "source_csv": _project_relative(csv_path),
        "seed": int(seed),
        "ratios": {
            "train": len(train_ids) / len(image_ids),
            "val": len(validation_ids) / len(image_ids),
        },
        "splits": {
            "train": train_ids,
            "val": validation_ids,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def _make_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a reproducible receipt-level train/validation split."
    )
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="Source MC-OCR CSV")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON manifest")
    parser.add_argument(
        "--validation-ratio",
        type=float,
        default=0.2,
        help="Fraction of receipt IDs assigned to validation (default: 0.2)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Generate the default or caller-configured split manifest."""
    args = _make_argument_parser().parse_args(argv)
    manifest = create_split(
        args.csv,
        args.output,
        validation_ratio=args.validation_ratio,
        seed=args.seed,
    )
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path
    splits = manifest["splits"]
    assert isinstance(splits, dict)
    print(
        f"Wrote split manifest to {output_path.resolve()}: "
        f"train={len(splits['train'])}, val={len(splits['val'])}, seed={args.seed}"
    )


if __name__ == "__main__":
    main()
