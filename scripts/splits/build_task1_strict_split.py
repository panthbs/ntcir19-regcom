#!/usr/bin/env python3
"""Build a strict English document-level split for RegCOM Task 1.

The official manifests reuse the same PDF identities across train and test. This
script creates an internal document-non-overlapping split from the union of the
released train/test annotations so the paper can report a stricter evaluation
slice with explicit artifact traceability.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))


from config.settings import settings


DEFAULT_VERSION = "english_strict_v1"
DEFAULT_TEST_DOCS = (
    "06-21_gb-_lvmh_rse2022",
    "2022-baytex-esg-report-final",
    "burberry_2020-21_esg",
    "esg-report-2022",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a strict English document split for RegCOM Task 1.")
    parser.add_argument("--language", default="english", choices=("english",), help="Language to split.")
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help="Split version directory name under data/derived/regcom/task1/splits/.",
    )
    parser.add_argument(
        "--test-cid",
        action="append",
        default=[],
        help="Override default held-out document ids. Repeatable.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.regcom_task1_derived_dir / "splits",
        help="Root directory for split artifacts.",
    )
    return parser.parse_args()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _filter_language(rows: list[dict[str, Any]], language: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("language")) == language]


def _load_union(language: str) -> dict[str, list[dict[str, Any]]]:
    manifest_dir = settings.regcom_task1_manifests_dir
    return {
        "subtask1": _filter_language(
            _load_jsonl(manifest_dir / "subtask1_train_all.jsonl") + _load_jsonl(manifest_dir / "subtask1_test_all.jsonl"),
            language,
        ),
        "subtask2": _filter_language(
            _load_jsonl(manifest_dir / "subtask2_train_all.jsonl") + _load_jsonl(manifest_dir / "subtask2_test_all.jsonl"),
            language,
        ),
        "documents": _filter_language(
            _load_jsonl(manifest_dir / "documents_train.jsonl") + _load_jsonl(manifest_dir / "documents_test.jsonl"),
            language,
        ),
    }


def _dedupe_documents(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for row in rows:
        doc_id = str(row.get("doc_id"))
        if doc_id not in seen:
            seen[doc_id] = dict(row)
            continue
        existing = seen[doc_id]
        existing["subtask2_record_count"] = int(existing.get("subtask2_record_count", 0) or 0) + int(
            row.get("subtask2_record_count", 0) or 0
        )
        existing["subtask1_group_count"] = int(existing.get("subtask1_group_count", 0) or 0) + int(
            row.get("subtask1_group_count", 0) or 0
        )
        existing["positive_page_count"] = int(existing.get("positive_page_count", 0) or 0) + int(
            row.get("positive_page_count", 0) or 0
        )
        merged_counts = Counter(existing.get("label_counts", {}))
        merged_counts.update(row.get("label_counts", {}))
        existing["label_counts"] = dict(sorted(merged_counts.items()))
    return sorted(seen.values(), key=lambda row: str(row.get("cid") or ""))


def _partition_rows(rows: list[dict[str, Any]], test_cids: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows = [row for row in rows if str(row.get("cid")) not in test_cids]
    test_rows = [row for row in rows if str(row.get("cid")) in test_cids]
    return train_rows, test_rows


def _summary_row(split: str, rows: list[dict[str, Any]], unit_key: str) -> dict[str, Any]:
    return {
        "split": split,
        unit_key: len(rows),
    }


def main() -> int:
    args = parse_args()
    test_cids = set(args.test_cid or DEFAULT_TEST_DOCS)
    union = _load_union(args.language)
    documents = _dedupe_documents(union["documents"])

    all_cids = {str(row.get("cid")) for row in documents}
    missing = sorted(test_cids - all_cids)
    if missing:
        raise SystemExit(f"Unknown held-out cids: {', '.join(missing)}")

    doc_train, doc_test = _partition_rows(documents, test_cids)
    st1_train, st1_test = _partition_rows(union["subtask1"], test_cids)
    st2_train, st2_test = _partition_rows(union["subtask2"], test_cids)

    output_dir = args.output_root.resolve() / args.version
    by_language_dir = output_dir / "by_language" / args.language
    _write_jsonl(by_language_dir / "documents_train.jsonl", doc_train)
    _write_jsonl(by_language_dir / "documents_test.jsonl", doc_test)
    _write_jsonl(by_language_dir / "subtask1_train.jsonl", st1_train)
    _write_jsonl(by_language_dir / "subtask1_test.jsonl", st1_test)
    _write_jsonl(by_language_dir / "subtask2_train.jsonl", st2_train)
    _write_jsonl(by_language_dir / "subtask2_test.jsonl", st2_test)

    summary_rows = []
    for split, docs, st1_rows, st2_rows in (
        ("train", doc_train, st1_train, st2_train),
        ("test", doc_test, st1_test, st2_test),
    ):
        summary_rows.append(
            {
                "split": split,
                "documents": len(docs),
                "subtask1_groups": len(st1_rows),
                "subtask2_records": len(st2_rows),
                "positive_subtask2_records": sum(
                    1 for row in st2_rows if str(row.get("label")) in {"yes", "yes but not complete"}
                ),
            }
        )
    _write_csv(
        output_dir / "split_summary.csv",
        ["split", "documents", "subtask1_groups", "subtask2_records", "positive_subtask2_records"],
        summary_rows,
    )

    doc_rows = []
    for scope, rows in (("train", doc_train), ("test", doc_test)):
        for row in rows:
            doc_rows.append(
                {
                    "split": scope,
                    "doc_id": row.get("doc_id"),
                    "cid": row.get("cid"),
                    "pdf_path": row.get("pdf_path"),
                    "subtask1_group_count": row.get("subtask1_group_count"),
                    "subtask2_record_count": row.get("subtask2_record_count"),
                    "positive_page_count": row.get("positive_page_count"),
                    "label_counts": json.dumps(row.get("label_counts", {}), ensure_ascii=False),
                }
            )
    _write_csv(
        output_dir / "document_assignment.csv",
        [
            "split",
            "doc_id",
            "cid",
            "pdf_path",
            "subtask1_group_count",
            "subtask2_record_count",
            "positive_page_count",
            "label_counts",
        ],
        doc_rows,
    )

    metadata = {
        "version": args.version,
        "language": args.language,
        "test_cids": sorted(test_cids),
        "train_cids": sorted(str(row.get("cid")) for row in doc_train),
        "test_doc_count": len(doc_test),
        "train_doc_count": len(doc_train),
    }
    (output_dir / "split_definition.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"output_dir={output_dir}")
    print(json.dumps(metadata, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())