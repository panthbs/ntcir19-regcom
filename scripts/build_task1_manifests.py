#!/usr/bin/env python3
"""Build canonical RegCOM Task 1 manifests from the raw release.

This normalizes the full raw release under ``data/raw/regcom/ntcir19/task1`` into
settings-driven JSONL artifacts under ``data/derived/regcom/task1/manifests``.
The output keeps the historical ``subtask1`` / ``subtask2`` split so existing
consumers can migrate without depending on the old root-level dataset layout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]

if str(_BOOTSTRAP_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_BOOTSTRAP_REPO_ROOT))


from config.settings import settings


LANGUAGES = ("english", "chinese", "french", "japanese", "korean", "thai")
POSITIVE_LABELS = {"yes", "yes but not complete"}
TRAIN_SUFFIX = "_knowledge_base.json"
TEST_SUFFIX = "_test.json"
SCHEMA_VERSION = "regcom.task1.manifests.v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RegCOM Task 1 normalized manifests.")
    parser.add_argument(
        "--raw-release-dir",
        type=Path,
        default=settings.regcom_task1_raw_release_dir,
        help="Canonical raw release directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.regcom_task1_manifests_dir,
        help="Output directory for normalized manifests.",
    )
    return parser.parse_args()


def _relative_to_repo(path: Path | None) -> str | None:
    if path is None:
        return None
    try:
        return str(path.resolve().relative_to(settings.repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _canonical_key(key: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", str(key).strip().lower()).strip("_")


def _normalize_row_keys(row: dict[str, Any]) -> dict[str, Any]:
    return {_canonical_key(str(key)): value for key, value in row.items()}


def _coerce_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _coerce_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    return None


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _normalize_slug(value: str) -> str:
    slug = re.sub(r"[^0-9a-z]+", "-", value.lower()).strip("-")
    return slug or value.lower()


def _pdf_key_variants(name: str) -> list[str]:
    stem = Path(name).stem if name else ""
    variants = []
    for candidate in (name, stem):
        text = _text(candidate)
        if not text:
            continue
        variants.append(text.lower())
        variants.append(re.sub(r"[^0-9a-z]+", "", text.lower()))
    return [variant for variant in variants if variant]


def _build_pdf_index(pdf_dir: Path) -> tuple[dict[str, Path], dict[str, list[Path]]]:
    exact: dict[str, Path] = {}
    fuzzy: dict[str, list[Path]] = {}
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        exact[pdf_path.stem.lower()] = pdf_path
        fuzzy.setdefault(re.sub(r"[^0-9a-z]+", "", pdf_path.stem.lower()), []).append(pdf_path)
    return exact, fuzzy


def _resolve_pdf_path(language: str, row: dict[str, Any], pdf_root: Path) -> Path | None:
    language_dir = pdf_root / language
    exact_index, fuzzy_index = _build_pdf_index(language_dir)
    candidates: list[str] = []

    file_stem = _text(row.get("file_stem"))
    if file_stem:
        stripped = re.sub(r"_[0-9]+$", "", file_stem)
        candidates.extend(_pdf_key_variants(stripped))

    cid = _text(row.get("cid"))
    if cid:
        candidates.extend(_pdf_key_variants(cid))

    for candidate in candidates:
        path = exact_index.get(candidate)
        if path is not None:
            return path
        fuzzy_matches = fuzzy_index.get(candidate, [])
        if len(fuzzy_matches) == 1:
            return fuzzy_matches[0]
    return None


def _normalize_record(
    raw_row: dict[str, Any],
    *,
    language: str,
    split: str,
    pdf_root: Path,
    sequence_id: int,
) -> dict[str, Any]:
    row = _normalize_row_keys(raw_row)

    cid = _text(row.get("cid")) or _text(row.get("cid_url")) or f"missing-cid-{sequence_id:06d}"
    cid_stem = Path(cid).stem
    pdf_path = _resolve_pdf_path(language, row, pdf_root)
    file_stem = _text(row.get("file_stem"))
    page = _coerce_int(row.get("page")) or _coerce_int(row.get("file_page_number"))
    doc_page = _coerce_int(row.get("document_page_number"))
    heading_or_fragment = _text(row.get("heading_or_fragment"))

    if language == "thai":
        value = row.get("confirmed_value") if row.get("confirmed_value") is not None else row.get("value")
        unit = row.get("confirmed_unit") if row.get("confirmed_unit") is not None else row.get("unit")
    else:
        value = row.get("value")
        unit = row.get("unit")

    doc_id = f"{language}::{_normalize_slug(cid_stem)}"
    sid = row.get("sid") if row.get("sid") is not None else row.get("code")

    return {
        "schema_version": SCHEMA_VERSION,
        "id": f"{split}_{language}_{sequence_id:06d}",
        "split": split,
        "language": language,
        "doc_id": doc_id,
        "cid": cid_stem,
        "sid": sid,
        "code": _text(row.get("code")) or _text(sid),
        "industry": _text(row.get("industry")),
        "sasb_standard": _text(row.get("sasb_standard")),
        "topic": _text(row.get("topic")),
        "metric": _text(row.get("metric")),
        "category": _text(row.get("category")),
        "unit": _text(unit),
        "value": value,
        "page": page,
        "document_page_number": doc_page,
        "file_stem": file_stem,
        "pdf_path": _relative_to_repo(pdf_path),
        "txt_path": None,
        "png_path": None,
        "heading_or_fragment": heading_or_fragment,
        "complete": _coerce_bool(row.get("complete")),
        "label": _text(row.get("label")),
        "check_cat": _coerce_bool(row.get("check_cat")),
        "check_unit": _coerce_bool(row.get("check_unit")),
    }


def _build_subtask1_records(subtask2_records: list[dict[str, Any]], language: str, split: str) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    for record in subtask2_records:
        key = (record["doc_id"], str(record["sid"]))
        if key not in groups:
            groups[key] = {
                "schema_version": SCHEMA_VERSION,
                "id": "",
                "split": split,
                "language": language,
                "doc_id": record["doc_id"],
                "cid": record["cid"],
                "sid": record["sid"],
                "code": record.get("code"),
                "industry": record.get("industry"),
                "sasb_standard": record.get("sasb_standard"),
                "topic": record.get("topic"),
                "metric": record.get("metric"),
                "category": record.get("category"),
                "unit": record.get("unit"),
                "pdf_path": record.get("pdf_path"),
                "gold_pages": [],
            }
        if record.get("label") in POSITIVE_LABELS:
            groups[key]["gold_pages"].append(
                {
                    "page": record.get("page"),
                    "document_page_number": record.get("document_page_number"),
                    "file_stem": record.get("file_stem"),
                    "txt_path": record.get("txt_path"),
                    "png_path": record.get("png_path"),
                    "heading_or_fragment": record.get("heading_or_fragment"),
                    "label": record.get("label"),
                    "complete": record.get("complete"),
                }
            )

    records = list(groups.values())
    for sequence_id, record in enumerate(records):
        sid_slug = _normalize_slug(str(record["sid"]))[:48]
        record["id"] = f"{split}_{language}_{record['cid']}_{sid_slug}_{sequence_id:04d}"
        record["gold_pages"] = sorted(
            record["gold_pages"],
            key=lambda item: (item.get("page") if item.get("page") is not None else 10**9),
        )
    return records


def _build_document_records(subtask2_records: list[dict[str, Any]], subtask1_records: list[dict[str, Any]], split: str, language: str) -> list[dict[str, Any]]:
    grouped_pages: dict[str, list[dict[str, Any]]] = {}
    for record in subtask2_records:
        grouped_pages.setdefault(record["doc_id"], []).append(record)

    grouped_groups: Counter[str] = Counter(record["doc_id"] for record in subtask1_records)
    documents: list[dict[str, Any]] = []
    for doc_id, rows in grouped_pages.items():
        first = rows[0]
        labels = Counter(str(row.get("label") or "<missing>") for row in rows)
        documents.append(
            {
                "schema_version": SCHEMA_VERSION,
                "split": split,
                "language": language,
                "doc_id": doc_id,
                "cid": first.get("cid"),
                "pdf_path": first.get("pdf_path"),
                "subtask2_record_count": len(rows),
                "subtask1_group_count": grouped_groups.get(doc_id, 0),
                "positive_page_count": sum(1 for row in rows if row.get("label") in POSITIVE_LABELS),
                "label_counts": dict(sorted(labels.items())),
            }
        )
    return sorted(documents, key=lambda row: (row["language"], row["cid"] or ""))


def _load_raw_rows(raw_release_dir: Path, split: str, language: str) -> list[dict[str, Any]]:
    if split == "train":
        path = raw_release_dir / "Training Set" / f"{language}{TRAIN_SUFFIX}"
    else:
        path = raw_release_dir / "Test Set" / f"{language}{TEST_SUFFIX}"
    return json.loads(path.read_text(encoding="utf-8"))


def _write_split_outputs(output_dir: Path, split: str, language_rows: dict[str, dict[str, list[dict[str, Any]]]]) -> None:
    by_language_dir = output_dir / "by_language"
    all_subtask1: list[dict[str, Any]] = []
    all_subtask2: list[dict[str, Any]] = []
    all_documents: list[dict[str, Any]] = []

    for language in LANGUAGES:
        payload = language_rows[language]
        subtask2_path = by_language_dir / language / f"subtask2_{split}.jsonl"
        subtask1_path = by_language_dir / language / f"subtask1_{split}.jsonl"
        _write_jsonl(subtask2_path, payload["subtask2"])
        _write_jsonl(subtask1_path, payload["subtask1"])
        all_subtask2.extend(payload["subtask2"])
        all_subtask1.extend(payload["subtask1"])
        all_documents.extend(payload["documents"])

    _write_jsonl(output_dir / f"subtask2_{split}_all.jsonl", all_subtask2)
    _write_jsonl(output_dir / f"subtask1_{split}_all.jsonl", all_subtask1)
    _write_jsonl(output_dir / f"documents_{split}.jsonl", all_documents)


def main() -> int:
    args = parse_args()
    raw_release_dir = args.raw_release_dir.resolve()
    output_dir = args.output_dir.resolve()
    pdf_root = raw_release_dir / "PDF"

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "raw_release_dir": _relative_to_repo(raw_release_dir),
        "output_dir": _relative_to_repo(output_dir),
        "splits": {},
    }

    for split in ("train", "test"):
        language_rows: dict[str, dict[str, list[dict[str, Any]]]] = {}
        split_summary: dict[str, Any] = {}
        for language in LANGUAGES:
            raw_rows = _load_raw_rows(raw_release_dir, split, language)
            subtask2_records = [
                _normalize_record(raw_row, language=language, split=split, pdf_root=pdf_root, sequence_id=idx)
                for idx, raw_row in enumerate(raw_rows)
            ]
            subtask1_records = _build_subtask1_records(subtask2_records, language, split)
            document_records = _build_document_records(subtask2_records, subtask1_records, split, language)
            language_rows[language] = {
                "subtask2": subtask2_records,
                "subtask1": subtask1_records,
                "documents": document_records,
            }
            split_summary[language] = {
                "subtask2_records": len(subtask2_records),
                "subtask1_groups": len(subtask1_records),
                "documents": len(document_records),
                "missing_pdf_paths": sum(1 for row in subtask2_records if not row.get("pdf_path")),
            }

        _write_split_outputs(output_dir, split, language_rows)
        summary["splits"][split] = split_summary

    summary_path = output_dir / "task1_manifest_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {summary_path}")
    for split, split_summary in summary["splits"].items():
        total_subtask2 = sum(item["subtask2_records"] for item in split_summary.values())
        total_subtask1 = sum(item["subtask1_groups"] for item in split_summary.values())
        total_docs = sum(item["documents"] for item in split_summary.values())
        missing_pdf_paths = sum(item["missing_pdf_paths"] for item in split_summary.values())
        print(
            f"{split}: subtask2={total_subtask2} subtask1={total_subtask1} documents={total_docs} missing_pdf_paths={missing_pdf_paths}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())