#!/usr/bin/env python3
"""Flatten Task 1 Subtask 2 run artifacts into paper-friendly summary tables."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_BOOTSTRAP_REPO_ROOT, _BOOTSTRAP_REPO_ROOT / "research/core/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from config.settings import settings


LABEL_ORDER = ("no", "yes but not complete", "yes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export flat Task 1 Subtask 2 tables from one run.")
    parser.add_argument("--run-id", help="Run identifier under data/runs/regcom/task1/.")
    parser.add_argument("--run-dir", type=Path, help="Explicit run directory containing config/results/summary JSON.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.regcom_task1_reports_dir / "subtask2",
        help="Directory under which the run-specific export folder will be written.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir is not None:
        candidate = args.run_dir.resolve()
    elif args.run_id:
        candidate = (settings.regcom_task1_runs_dir / args.run_id).resolve()
    else:
        candidates = sorted(
            path
            for path in settings.regcom_task1_runs_dir.glob("task1_subtask2_*")
            if path.is_dir()
        )
        if not candidates:
            raise FileNotFoundError(f"No Task 1 Subtask 2 runs found under {settings.regcom_task1_runs_dir}")
        candidate = candidates[-1]

    required = [candidate / "config.json", candidate / "results.json", candidate / "summary.json"]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Run directory is missing required artifacts: {', '.join(missing)}")
    return candidate


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _record_rows(results_payload: dict[str, Any]) -> list[dict[str, Any]]:
    config = results_payload["config"]
    rows: list[dict[str, Any]] = []
    for record in results_payload.get("records", []):
        rows.append(
            {
                "run_id": config.get("run_id"),
                "split": record.get("split"),
                "language": record.get("language"),
                "doc_id": record.get("doc_id"),
                "cid": record.get("cid"),
                "sid": record.get("sid"),
                "code": record.get("code"),
                "page": record.get("page"),
                "label": record.get("label"),
                "predicted_label": record.get("predicted_label"),
                "correct": record.get("correct"),
                "verifier_input_mode": record.get("verifier_input_mode"),
                "evidence_source_policy": record.get("evidence_source_policy"),
                "page_text_source": record.get("page_text_source"),
                "page_text_chars": record.get("page_text_chars"),
                "page_image_status": record.get("page_image_status"),
                "page_image_path": record.get("page_image_path"),
                "page_dpi": record.get("page_dpi"),
                "classifier_status": record.get("classifier_status"),
                "topic": record.get("topic"),
                "metric": record.get("metric"),
                "category": record.get("category"),
                "unit": record.get("unit"),
                "value": record.get("value"),
                "reasoning": record.get("reasoning"),
                "pdf_path": record.get("pdf_path"),
            }
        )
    return rows


def _language_rows(summary_payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for language, payload in summary_payload.get("per_language", {}).items():
        row = {
            "run_id": summary_payload.get("run_id"),
            "language": language,
            "records": payload.get("records"),
            "documents": payload.get("documents"),
            "macro_precision": payload.get("macro", {}).get("precision"),
            "macro_recall": payload.get("macro", {}).get("recall"),
            "macro_f1": payload.get("macro", {}).get("f1"),
            "weighted_f1": payload.get("weighted_f1"),
            "accuracy": payload.get("accuracy"),
            "missing_page_text_records": payload.get("missing_page_text_records"),
            "missing_page_image_records": payload.get("missing_page_image_records"),
            "failed_predictions": payload.get("failed_predictions"),
            "page_text_sources": json.dumps(payload.get("page_text_sources", {}), ensure_ascii=False),
            "verifier_input_modes": json.dumps(payload.get("verifier_input_modes", {}), ensure_ascii=False),
            "label_distribution": json.dumps(payload.get("label_distribution", {}), ensure_ascii=False),
            "prediction_distribution": json.dumps(payload.get("prediction_distribution", {}), ensure_ascii=False),
        }
        for label in LABEL_ORDER:
            label_payload = payload.get("per_label", {}).get(label, {})
            slug = label.replace(" ", "_").replace("-", "_")
            row[f"{slug}_precision"] = label_payload.get("precision")
            row[f"{slug}_recall"] = label_payload.get("recall")
            row[f"{slug}_f1"] = label_payload.get("f1")
            row[f"{slug}_support"] = label_payload.get("support")
        rows.append(row)
    return rows


def _overall_row(summary_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": summary_payload.get("run_id"),
        "split": summary_payload.get("split"),
        "language_scope": summary_payload.get("language"),
        "languages": json.dumps(summary_payload.get("languages", []), ensure_ascii=False),
        "records": summary_payload.get("records"),
        "documents": summary_payload.get("documents"),
        "macro_precision": summary_payload.get("macro", {}).get("precision"),
        "macro_recall": summary_payload.get("macro", {}).get("recall"),
        "macro_f1": summary_payload.get("macro", {}).get("f1"),
        "weighted_f1": summary_payload.get("weighted_f1"),
        "accuracy": summary_payload.get("accuracy"),
        "missing_page_text_records": summary_payload.get("missing_page_text_records"),
        "missing_page_image_records": summary_payload.get("missing_page_image_records"),
        "failed_predictions": summary_payload.get("failed_predictions"),
        "page_text_sources": json.dumps(summary_payload.get("page_text_sources", {}), ensure_ascii=False),
        "verifier_input_modes": json.dumps(summary_payload.get("verifier_input_modes", {}), ensure_ascii=False),
    }


def _confusion_rows(scope: str, payload: dict[str, Any], language: str | None = None) -> list[dict[str, Any]]:
    labels = payload.get("confusion_matrix", {}).get("labels", [])
    matrix = payload.get("confusion_matrix", {}).get("matrix", [])
    rows: list[dict[str, Any]] = []
    for true_index, true_label in enumerate(labels):
        for pred_index, predicted_label in enumerate(labels):
            value = 0
            if true_index < len(matrix) and pred_index < len(matrix[true_index]):
                value = matrix[true_index][pred_index]
            rows.append(
                {
                    "scope": scope,
                    "language": language or "all",
                    "true_label": true_label,
                    "predicted_label": predicted_label,
                    "count": value,
                }
            )
    return rows


def main() -> int:
    args = parse_args()
    run_dir = _resolve_run_dir(args)
    config_payload = _load_json(run_dir / "config.json")
    results_payload = _load_json(run_dir / "results.json")
    summary_payload = _load_json(run_dir / "summary.json")

    run_id = str(config_payload.get("run_id") or run_dir.name)
    output_dir = args.output_root.resolve() / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    record_rows = _record_rows(results_payload)
    language_rows = _language_rows(summary_payload)
    overall_row = _overall_row(summary_payload)
    confusion_rows = _confusion_rows("overall", summary_payload)
    for language, payload in summary_payload.get("per_language", {}).items():
        confusion_rows.extend(_confusion_rows("language", payload, language=language))

    _write_csv(
        output_dir / "record_details.csv",
        [
            "run_id",
            "split",
            "language",
            "doc_id",
            "cid",
            "sid",
            "code",
            "page",
            "label",
            "predicted_label",
            "correct",
            "verifier_input_mode",
            "evidence_source_policy",
            "page_text_source",
            "page_text_chars",
            "page_image_status",
            "page_image_path",
            "page_dpi",
            "classifier_status",
            "topic",
            "metric",
            "category",
            "unit",
            "value",
            "reasoning",
            "pdf_path",
        ],
        record_rows,
    )
    _write_csv(
        output_dir / "language_summary.csv",
        [
            "run_id",
            "language",
            "records",
            "documents",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "accuracy",
            "missing_page_text_records",
            "missing_page_image_records",
            "failed_predictions",
            "page_text_sources",
            "verifier_input_modes",
            "label_distribution",
            "prediction_distribution",
            "no_precision",
            "no_recall",
            "no_f1",
            "no_support",
            "yes_but_not_complete_precision",
            "yes_but_not_complete_recall",
            "yes_but_not_complete_f1",
            "yes_but_not_complete_support",
            "yes_precision",
            "yes_recall",
            "yes_f1",
            "yes_support",
        ],
        language_rows,
    )
    _write_csv(output_dir / "overall_summary.csv", list(overall_row.keys()), [overall_row])
    _write_csv(
        output_dir / "confusion_matrices.csv",
        ["scope", "language", "true_label", "predicted_label", "count"],
        confusion_rows,
    )

    metadata = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "run_id": run_id,
    }
    (output_dir / "reproducibility_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"output_dir={output_dir}")
    print(f"record_rows={len(record_rows)} language_rows={len(language_rows)} confusion_rows={len(confusion_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())