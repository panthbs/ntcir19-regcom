#!/usr/bin/env python3
"""Inventory the canonical RegCOM Task 1 raw release.

This script treats the shared raw release under ``data/raw/regcom/ntcir19/task1``
as immutable input. It produces lightweight manifest artifacts under
``data/derived/regcom/task1/manifests`` so downstream pipelines can inspect the
release structure without hard-coding the old root-level dataset folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]

if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))


from config.settings import settings


RAW_RELEASE_DIR = settings.regcom_task1_raw_release_dir
DEFAULT_OUTPUT_JSON = settings.regcom_task1_manifests_dir / "task1_release_inventory.json"
DEFAULT_OUTPUT_CSV = settings.regcom_task1_manifests_dir / "task1_release_summary.csv"
PDF_DIR = RAW_RELEASE_DIR / "PDF"
TRAINING_SET_DIR = RAW_RELEASE_DIR / "Training Set"
TEST_SET_DIR = RAW_RELEASE_DIR / "Test Set"
SCHEMA_VERSION = "regcom.task1.release_inventory.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inventory the canonical RegCOM Task 1 raw release.")
    parser.add_argument(
        "--raw-release-dir",
        type=Path,
        default=RAW_RELEASE_DIR,
        help="Canonical raw release directory to inventory.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Path for the JSON inventory artifact.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Path for the flat CSV summary artifact.",
    )
    return parser.parse_args()


def _relative_to_repo(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(settings.repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list):
        raise ValueError(f"Expected a list payload in {path}.")
    return [row for row in payload if isinstance(row, dict)]


def _first_nonempty(row: dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        text = str(value).strip() if value is not None else ""
        if text:
            return text
    return ""


def _collect_label_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        label = _first_nonempty(row, "label", "Label") or "<missing>"
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def _build_split_inventory(split: str, split_dir: Path, suffix: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for json_path in sorted(split_dir.glob(f"*{suffix}.json")):
        language = json_path.stem.removesuffix(suffix)
        rows = _read_json_rows(json_path)
        unique_cids = {
            _first_nonempty(row, "cid", "CID")
            for row in rows
            if _first_nonempty(row, "cid", "CID")
        }
        file_stems = {
            _first_nonempty(row, "file_stem", "File Stem")
            for row in rows
            if _first_nonempty(row, "file_stem", "File Stem")
        }
        records.append(
            {
                "resource_type": f"{split}_json",
                "split": split,
                "language": language,
                "path": _relative_to_repo(json_path),
                "row_count": len(rows),
                "unique_cid_count": len(unique_cids),
                "unique_file_stem_count": len(file_stems),
                "label_counts": _collect_label_counts(rows),
            }
        )
    return records


def _build_pdf_inventory(pdf_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for language_dir in sorted(path for path in pdf_dir.iterdir() if path.is_dir()):
        pdf_count = sum(1 for path in language_dir.rglob("*") if path.is_file() and path.suffix.lower() == ".pdf")
        records.append(
            {
                "resource_type": "pdf_corpus",
                "split": "pdf",
                "language": language_dir.name,
                "path": _relative_to_repo(language_dir),
                "row_count": pdf_count,
                "unique_cid_count": pdf_count,
                "unique_file_stem_count": pdf_count,
                "label_counts": {},
            }
        )
    return records


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "resource_type",
        "split",
        "language",
        "path",
        "row_count",
        "unique_cid_count",
        "unique_file_stem_count",
        "label_counts_json",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "resource_type": row["resource_type"],
                    "split": row["split"],
                    "language": row["language"],
                    "path": row["path"],
                    "row_count": row["row_count"],
                    "unique_cid_count": row["unique_cid_count"],
                    "unique_file_stem_count": row["unique_file_stem_count"],
                    "label_counts_json": json.dumps(row["label_counts"], ensure_ascii=False, sort_keys=True),
                }
            )


def main() -> int:
    args = parse_args()
    raw_release_dir = args.raw_release_dir.resolve()
    training_set_dir = raw_release_dir / "Training Set"
    test_set_dir = raw_release_dir / "Test Set"
    pdf_dir = raw_release_dir / "PDF"

    for required_dir in (training_set_dir, test_set_dir, pdf_dir):
        if not required_dir.exists():
            raise FileNotFoundError(f"Required directory is missing: {required_dir}")

    training_records = _build_split_inventory("training", training_set_dir, "_knowledge_base")
    test_records = _build_split_inventory("test", test_set_dir, "_test")
    pdf_records = _build_pdf_inventory(pdf_dir)
    summary_rows = training_records + test_records + pdf_records

    inventory = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_release_dir": _relative_to_repo(raw_release_dir),
        "training_sets": training_records,
        "test_sets": test_records,
        "pdf_inventory": pdf_records,
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_csv(args.output_csv, summary_rows)

    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_csv}")
    print(f"training files: {len(training_records)}")
    print(f"test files: {len(test_records)}")
    print(f"pdf languages: {len(pdf_records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())