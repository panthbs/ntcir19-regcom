#!/usr/bin/env python3
"""Build manuscript-ready RegCOM Task 1 tables from run artifacts."""

from __future__ import annotations
import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_BOOTSTRAP_REPO_ROOT, _BOOTSTRAP_REPO_ROOT / "research/core/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from config.settings import settings


LANGUAGES = ("english", "chinese", "french", "japanese", "korean", "thai")
SUBTASK2_LABELS = ("no", "yes but not complete", "yes")
STRICT_SUBTASK1_MANIFEST = "english_strict_v1/by_language/english/subtask1_test.jsonl"
STRICT_SUBTASK2_MANIFEST = "english_strict_v1/by_language/english/subtask2_test.jsonl"
DEFAULT_PAPER_DIR = _BOOTSTRAP_REPO_ROOT / "paper"
SOURCE_ALIGNMENT_ANOMALIES_PATH = settings.regcom_task1_derived_dir / "diagnostics" / "source_alignment_anomalies.json"


@dataclass(frozen=True)
class RunBundle:
    run_dir: Path
    config: dict[str, Any]
    summary: dict[str, Any]
    results: dict[str, Any]

    @property
    def run_id(self) -> str:
        return str(self.config.get("run_id") or self.run_dir.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export paper tables from RegCOM Task 1 run artifacts.")
    parser.add_argument(
        "--paper-dir",
        type=Path,
        default=DEFAULT_PAPER_DIR,
        help="Paper directory containing tables/ and figures/ subdirectories.",
    )
    parser.add_argument(
        "--subtask1-official-english-run",
        help="Optional explicit run id for the official English Subtask 1 evaluation.",
    )
    parser.add_argument(
        "--subtask1-strict-run",
        help="Optional explicit run id for the strict-split English Subtask 1 evaluation.",
    )
    parser.add_argument(
        "--subtask1-vlm-reference-run",
        help="Optional explicit lexical-reference run id for the focused VLM-guided Subtask 1 comparison table.",
    )
    parser.add_argument(
        "--subtask1-vlm-guided-run",
        help="Optional explicit VLM-guided run id for the focused Subtask 1 comparison table.",
    )
    parser.add_argument(
        "--subtask1-vlm-reference-run-map",
        action="append",
        default=[],
        metavar="LANGUAGE=RUN_ID",
        help="Optional per-language lexical-reference run id for multilingual VLM comparisons; repeat per language.",
    )
    parser.add_argument(
        "--subtask1-vlm-guided-run-map",
        action="append",
        default=[],
        metavar="LANGUAGE=RUN_ID",
        help="Optional per-language VLM-guided run id for multilingual Subtask 1 comparisons; repeat per language.",
    )
    parser.add_argument(
        "--subtask2-official-run",
        help="Optional explicit run id for the official multilingual Subtask 2 text-only no-excerpt evaluation.",
    )
    parser.add_argument(
        "--subtask2-text-run",
        help="Optional explicit run id for the multilingual Subtask 2 text-only no-excerpt evaluation.",
    )
    parser.add_argument(
        "--subtask2-image-run",
        help="Optional explicit run id for the multilingual Subtask 2 image-only page evaluation.",
    )
    parser.add_argument(
        "--subtask2-text-image-run",
        help="Optional explicit run id for the multilingual Subtask 2 text-plus-image page evaluation.",
    )
    parser.add_argument(
        "--subtask2-excerpt-run",
        help="Optional explicit run id for the Subtask 2 excerpt-first diagnostic evaluation.",
    )
    parser.add_argument(
        "--subtask2-strict-run",
        help="Optional explicit run id for the strict-split English Subtask 2 evaluation.",
    )
    parser.add_argument(
        "--subtask2-fitz-run",
        help="Deprecated compatibility option; the main Subtask 2 comparison now uses --subtask2-text-run.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Emit partial assets when some expected runs are still missing.",
    )
    parser.add_argument(
        "--exclude-doc-ids",
        action="append",
        default=[],
        metavar="DOC_ID[,DOC_ID...]",
        help="Document ids to exclude from paper aggregations; repeat or comma-separate values.",
    )
    return parser.parse_args()


def _parse_excluded_doc_ids(values: list[str]) -> set[str]:
    doc_ids: set[str] = set()
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                doc_ids.add(item)
    return doc_ids


def _parse_language_run_map(values: list[str], *, option_name: str) -> dict[str, str]:
    run_map: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{option_name} entries must be LANGUAGE=RUN_ID, got: {value}")
        language, run_id = (part.strip() for part in value.split("=", 1))
        if language not in LANGUAGES:
            raise ValueError(f"{option_name} has unsupported language: {language}")
        if not run_id:
            raise ValueError(f"{option_name} has an empty run id for language: {language}")
        if language in run_map:
            raise ValueError(f"{option_name} repeats language: {language}")
        run_map[language] = run_id
    return run_map


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(settings.repo_root.resolve()))
    except ValueError:
        return str(path)


def _load_source_alignment_anomalies() -> dict[str, Any]:
    if not SOURCE_ALIGNMENT_ANOMALIES_PATH.exists():
        return {
            "registry_path": _repo_relative(SOURCE_ALIGNMENT_ANOMALIES_PATH),
            "schema_version": "regcom.task1.diagnostics.source_alignment_anomalies.v1",
            "last_verified": None,
            "anomalies": [],
        }
    payload = _load_json(SOURCE_ALIGNMENT_ANOMALIES_PATH)
    anomalies = payload.get("anomalies") if isinstance(payload.get("anomalies"), list) else []
    return {
        "registry_path": _repo_relative(SOURCE_ALIGNMENT_ANOMALIES_PATH),
        "schema_version": payload.get("schema_version"),
        "last_verified": payload.get("last_verified"),
        "anomalies": anomalies,
    }


def _source_alignment_anomalies_for_language(
    anomaly_payload: dict[str, Any],
    language: str,
) -> list[dict[str, Any]]:
    return [
        anomaly
        for anomaly in anomaly_payload.get("anomalies", [])
        if str(anomaly.get("language") or "") == language
    ]


def _source_alignment_anomaly_summary(
    anomaly_payload: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    language: str | None = None,
) -> dict[str, Any]:
    anomalies = [
        anomaly
        for anomaly in anomaly_payload.get("anomalies", [])
        if language is None or str(anomaly.get("language") or "") == language
    ]
    affected_keys = {
        (str(anomaly.get("doc_id") or ""), str(anomaly.get("cid") or ""))
        for anomaly in anomalies
    }
    affected_metrics = sum(
        1
        for row in rows
        if (str(row.get("doc_id") or ""), str(row.get("cid") or "")) in affected_keys
    )
    return {
        "registry_path": anomaly_payload.get("registry_path"),
        "count": len(anomalies),
        "affected_languages": sorted({str(anomaly.get("language") or "") for anomaly in anomalies if anomaly.get("language")} ),
        "affected_cids": sorted({str(anomaly.get("cid") or "") for anomaly in anomalies if anomaly.get("cid")} ),
        "affected_paired_metrics": affected_metrics,
        "items": anomalies,
    }


def _load_run_bundle(run_dir: Path) -> RunBundle:
    return RunBundle(
        run_dir=run_dir,
        config=_load_json(run_dir / "config.json"),
        summary=_load_json(run_dir / "summary.json"),
        results=_load_json(run_dir / "results.json"),
    )


def _iter_run_bundles(pattern: str) -> list[RunBundle]:
    bundles: list[RunBundle] = []
    for run_dir in sorted(settings.regcom_task1_runs_dir.glob(pattern)):
        if not run_dir.is_dir():
            continue
        required = [run_dir / "config.json", run_dir / "summary.json", run_dir / "results.json"]
        if not all(path.exists() for path in required):
            continue
        bundles.append(_load_run_bundle(run_dir))
    return bundles


def _manifest_contains(config: dict[str, Any], needle: str | None) -> bool:
    manifest_path = str(config.get("manifest_path") or "")
    if needle is None:
        return manifest_path == ""
    return needle in manifest_path


def _find_latest_run(
    pattern: str,
    predicate: Callable[[RunBundle], bool],
    description: str,
    allow_missing: bool,
) -> RunBundle | None:
    matches = [bundle for bundle in _iter_run_bundles(pattern) if predicate(bundle)]
    if matches:
        return matches[-1]
    if allow_missing:
        return None
    raise FileNotFoundError(f"Could not find run for {description}")


def _find_run_by_id(run_id: str, allow_missing: bool) -> RunBundle | None:
    run_dir = settings.regcom_task1_runs_dir / run_id
    if run_dir.exists():
        return _load_run_bundle(run_dir)
    if allow_missing:
        return None
    raise FileNotFoundError(f"Run id not found: {run_id}")


def _find_subtask1_run(
    language: str,
    *,
    manifest_needle: str | None,
    max_sections: int,
    max_pages_per_section: int,
    allow_missing: bool,
) -> RunBundle | None:
    return _find_latest_run(
        "task1_toc_*",
        lambda bundle: (
            str(bundle.config.get("split")) == "test"
            and str(bundle.config.get("language")) == language
            and int(bundle.config.get("limit_docs") or 0) == 0
            and not bundle.config.get("cids")
            and str(bundle.config.get("verifier")) == "heuristic"
            and int(bundle.config.get("max_sections") or 0) == max_sections
            and int(bundle.config.get("max_pages_per_section") or 0) == max_pages_per_section
            and _manifest_contains(bundle.config, manifest_needle)
        ),
        description=f"Subtask 1 run ({language}, manifest={manifest_needle}, max_sections={max_sections}, max_pages={max_pages_per_section})",
        allow_missing=allow_missing,
    )


def _find_subtask2_run(
    *,
    language: str,
    page_text_source: str,
    verifier_input_mode: str | None = None,
    evidence_source_policy: str | None = None,
    manifest_needle: str | None,
    run_id: str | None,
    allow_missing: bool,
    exemplars: str = "none",
) -> RunBundle | None:
    """Resolve one Subtask 2 run.

    ``exemplars`` defaults to ``"none"`` so that few-shot runs can never be picked
    up as the reported zero-shot system: they share every other config field, and
    being newer they would otherwise win the "latest matching run" search and
    silently restate the numbers already published in the draft.
    """
    if run_id:
        return _find_run_by_id(run_id, allow_missing=allow_missing)
    return _find_latest_run(
        "task1_subtask2_*",
        lambda bundle: (
            str(bundle.config.get("split")) == "test"
            and str(bundle.config.get("language")) == language
            and int(bundle.config.get("limit_records") or 0) == 0
            and int(bundle.config.get("sample_records") or 0) == 0
            and not bundle.config.get("cids")
            and str(bundle.config.get("page_text_source")) == page_text_source
            and (verifier_input_mode is None or str(bundle.config.get("verifier_input_mode") or "text_only") == verifier_input_mode)
            and (evidence_source_policy is None or str(bundle.config.get("evidence_source_policy") or "") == evidence_source_policy)
            and str(bundle.config.get("exemplars") or "none") == exemplars
            and _manifest_contains(bundle.config, manifest_needle)
        ),
        description=(
            "Subtask 2 run "
            f"(language={language}, page_text_source={page_text_source}, "
            f"verifier_input_mode={verifier_input_mode}, exemplars={exemplars}, "
            f"manifest={manifest_needle})"
        ),
        allow_missing=allow_missing,
    )


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _pct(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{value * 100:.1f}"


def _tex_escape(value: str) -> str:
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
    }
    escaped = value
    for old, new in replacements.items():
        escaped = escaped.replace(old, new)
    return escaped


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _doc_id_is_excluded(value: Any, excluded_doc_ids: set[str]) -> bool:
    return str(value or "") in excluded_doc_ids


def _filtered_subtask1_documents(bundle: RunBundle | None, excluded_doc_ids: set[str]) -> list[dict[str, Any]]:
    if bundle is None:
        return []
    return [
        document
        for document in bundle.results.get("documents", [])
        if not _doc_id_is_excluded(document.get("doc_id"), excluded_doc_ids)
    ]


def _subtask1_summary(bundle: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> dict[str, Any] | None:
    if bundle is None:
        return None
    excluded_doc_ids = excluded_doc_ids or set()
    documents = _filtered_subtask1_documents(bundle, excluded_doc_ids)
    metric_rows: list[dict[str, Any]] = []
    for document in documents:
        doc_id = str(document.get("doc_id") or "")
        cid = str(document.get("cid") or doc_id)
        for metric in document.get("metrics", []):
            row = dict(metric)
            row["doc_id"] = doc_id
            row["cid"] = cid
            metric_rows.append(row)
    macro = _macro_from_metric_rows(metric_rows)
    toc_failed_documents = sum(1 for document in documents if document.get("toc_error"))
    return {
        "run_id": bundle.run_id,
        "documents": len(documents),
        "metrics": len(metric_rows),
        "precision": _float_or_none(macro.get("precision")),
        "recall": _float_or_none(macro.get("recall")),
        "f1": _float_or_none(macro.get("f1")),
        "toc_failed_documents": toc_failed_documents,
        "manifest_path": bundle.config.get("manifest_path"),
        "max_sections": int(bundle.config.get("max_sections") or 0),
        "max_pages_per_section": int(bundle.config.get("max_pages_per_section") or 0),
        "method_label": bundle.config.get("method_label"),
        "run_profile": bundle.config.get("run_profile"),
        "locator_method": bundle.config.get("locator_method"),
        "section_reasoner": bundle.config.get("section_reasoner"),
        "verifier": bundle.config.get("verifier"),
        "limit_docs": int(bundle.config.get("limit_docs") or 0),
        "cids": bundle.config.get("cids") or [],
    }


def _subtask1_metric_index(bundle: RunBundle | None) -> tuple[list[tuple[str, str, str, str, int]], dict[tuple[str, str, str, str, int], dict[str, Any]]]:
    if bundle is None:
        return [], {}
    ordered_keys: list[tuple[str, str, str, str, int]] = []
    indexed: dict[tuple[str, str, str, str, int], dict[str, Any]] = {}
    duplicate_counts: dict[tuple[str, str, str, str], int] = {}
    for document in bundle.results.get("documents", []):
        doc_id = str(document.get("doc_id") or "")
        cid = str(document.get("cid") or doc_id)
        for metric in document.get("metrics", []):
            sid = str(metric.get("sid") or "")
            metric_name = str(metric.get("metric") or "")
            base_key = (doc_id, cid, sid, metric_name)
            duplicate_index = duplicate_counts.get(base_key, 0)
            duplicate_counts[base_key] = duplicate_index + 1
            key = (*base_key, duplicate_index)
            row = dict(metric)
            row["doc_id"] = doc_id
            row["cid"] = cid
            row["_document_toc_entries"] = document.get("toc_entries") or []
            ordered_keys.append(key)
            indexed[key] = row
    return ordered_keys, indexed


def _aligned_subtask1_metrics(
    reference_bundle: RunBundle | None,
    guided_bundle: RunBundle | None,
    excluded_doc_ids: set[str] | None = None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    excluded_doc_ids = excluded_doc_ids or set()
    reference_order, reference_index = _subtask1_metric_index(reference_bundle)
    _, guided_index = _subtask1_metric_index(guided_bundle)
    return [
        (reference_index[key], guided_index[key])
        for key in reference_order
        if key in guided_index and key[0] not in excluded_doc_ids
    ]


def _metric_has_gold(row: dict[str, Any]) -> bool:
    return bool(row.get("gold_pages") or [])


def _macro_from_metric_rows(rows: list[dict[str, Any]]) -> dict[str, float | None]:
    if not rows:
        return {"precision": None, "recall": None, "f1": None}
    return {
        "precision": sum(float(row.get("scores", {}).get("precision") or 0.0) for row in rows) / len(rows),
        "recall": sum(float(row.get("scores", {}).get("recall") or 0.0) for row in rows) / len(rows),
        "f1": sum(float(row.get("scores", {}).get("f1") or 0.0) for row in rows) / len(rows),
    }


def _mean_delta(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> float | None:
    if not pairs:
        return None
    return sum(
        float(guided.get("scores", {}).get("f1") or 0.0) - float(reference.get("scores", {}).get("f1") or 0.0)
        for reference, guided in pairs
    ) / len(pairs)


def _delta_pct(value: float | None) -> str:
    if value is None:
        return "--"
    return f"{value * 100:+.1f}"


def _subtask2_records(
    bundle: RunBundle | None,
    *,
    language: str | None = None,
    excluded_doc_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    if bundle is None:
        return []
    excluded_doc_ids = excluded_doc_ids or set()
    rows: list[dict[str, Any]] = []
    for record in bundle.results.get("records", []):
        if language is not None and str(record.get("language") or "") != language:
            continue
        if _doc_id_is_excluded(record.get("doc_id"), excluded_doc_ids):
            continue
        rows.append(record)
    return rows


def _safe_divide(numerator: float, denominator: float) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _summarize_subtask2_records(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "records": 0,
            "documents": 0,
            "macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            "weighted_f1": 0.0,
            "accuracy": 0.0,
            "per_label": {},
            "confusion_matrix": {"labels": list(SUBTASK2_LABELS), "matrix": []},
            "label_distribution": {},
            "prediction_distribution": {},
            "page_text_sources": {},
            "verifier_input_modes": {},
            "missing_page_text_records": 0,
            "missing_page_image_records": 0,
            "failed_predictions": 0,
        }

    true_labels = [str(row.get("label") or "") for row in rows]
    predicted_labels = [str(row.get("predicted_label") or "") for row in rows]
    per_label: dict[str, dict[str, float | int]] = {}
    matrix: list[list[int]] = []

    for true_label in SUBTASK2_LABELS:
        matrix_row: list[int] = []
        for predicted_label in SUBTASK2_LABELS:
            matrix_row.append(
                sum(
                    1
                    for actual, predicted in zip(true_labels, predicted_labels, strict=False)
                    if actual == true_label and predicted == predicted_label
                )
            )
        matrix.append(matrix_row)

    for label in SUBTASK2_LABELS:
        tp = sum(1 for actual, predicted in zip(true_labels, predicted_labels, strict=False) if actual == label and predicted == label)
        fp = sum(1 for actual, predicted in zip(true_labels, predicted_labels, strict=False) if actual != label and predicted == label)
        fn = sum(1 for actual, predicted in zip(true_labels, predicted_labels, strict=False) if actual == label and predicted != label)
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1 = 0.0 if precision + recall == 0 else (2 * precision * recall) / (precision + recall)
        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": sum(1 for actual in true_labels if actual == label),
        }

    correct = sum(1 for actual, predicted in zip(true_labels, predicted_labels, strict=False) if actual == predicted)
    records = len(rows)
    return {
        "records": records,
        "documents": len({str(row.get("doc_id") or "") for row in rows}),
        "macro": {
            "precision": sum(float(per_label[label]["precision"]) for label in SUBTASK2_LABELS) / len(SUBTASK2_LABELS),
            "recall": sum(float(per_label[label]["recall"]) for label in SUBTASK2_LABELS) / len(SUBTASK2_LABELS),
            "f1": sum(float(per_label[label]["f1"]) for label in SUBTASK2_LABELS) / len(SUBTASK2_LABELS),
        },
        "weighted_f1": sum(float(per_label[label]["f1"]) * int(per_label[label]["support"]) for label in SUBTASK2_LABELS) / records,
        "accuracy": correct / records,
        "per_label": per_label,
        "confusion_matrix": {"labels": list(SUBTASK2_LABELS), "matrix": matrix},
        "label_distribution": dict(Counter(true_labels)),
        "prediction_distribution": dict(Counter(predicted_labels)),
        "page_text_sources": dict(Counter(str(row.get("page_text_source") or "") for row in rows)),
        "verifier_input_modes": dict(Counter(str(row.get("verifier_input_mode") or "") for row in rows)),
        "missing_page_text_records": sum(
            1
            for row in rows
            if row.get("verifier_input_mode") in {"text_only", "text_plus_image"} and not row.get("page_text_chars")
        ),
        "missing_page_image_records": sum(
            1
            for row in rows
            if row.get("verifier_input_mode") in {"image_only", "text_plus_image"} and not row.get("page_image_path")
        ),
        "failed_predictions": sum(1 for row in rows if row.get("classifier_status") != "ok"),
    }


def _subtask2_language_summary(
    bundle: RunBundle | None,
    language: str,
    excluded_doc_ids: set[str] | None = None,
) -> dict[str, Any] | None:
    if bundle is None:
        return None
    rows = _subtask2_records(bundle, language=language, excluded_doc_ids=excluded_doc_ids)
    if not rows:
        return None
    payload = _summarize_subtask2_records(rows)
    macro = payload.get("macro", {})
    return {
        "run_id": bundle.run_id,
        "records": int(payload.get("records") or 0),
        "documents": int(payload.get("documents") or 0),
        "precision": _float_or_none(macro.get("precision")),
        "recall": _float_or_none(macro.get("recall")),
        "f1": _float_or_none(macro.get("f1")),
        "accuracy": _float_or_none(payload.get("accuracy")),
        "page_text_sources": payload.get("page_text_sources", {}),
        "verifier_input_modes": payload.get("verifier_input_modes", {}),
        "page_text_source": bundle.config.get("page_text_source"),
        "verifier_input_mode": bundle.config.get("verifier_input_mode", "text_only"),
        "evidence_source_policy": bundle.config.get("evidence_source_policy"),
        "failed_predictions": int(payload.get("failed_predictions") or 0),
        "missing_page_text_records": int(payload.get("missing_page_text_records") or 0),
        "missing_page_image_records": int(payload.get("missing_page_image_records") or 0),
        "per_label": payload.get("per_label", {}),
        "confusion_matrix": payload.get("confusion_matrix", {}),
        "label_distribution": payload.get("label_distribution", {}),
        "prediction_distribution": payload.get("prediction_distribution", {}),
    }


def _subtask2_overall_summary(bundle: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> dict[str, Any] | None:
    if bundle is None:
        return None
    rows = _subtask2_records(bundle, excluded_doc_ids=excluded_doc_ids)
    payload = _summarize_subtask2_records(rows)
    macro = payload.get("macro", {})
    return {
        "run_id": bundle.run_id,
        "records": int(payload.get("records") or 0),
        "documents": int(payload.get("documents") or 0),
        "precision": _float_or_none(macro.get("precision")),
        "recall": _float_or_none(macro.get("recall")),
        "f1": _float_or_none(macro.get("f1")),
        "accuracy": _float_or_none(payload.get("accuracy")),
        "page_text_sources": payload.get("page_text_sources", {}),
        "verifier_input_modes": payload.get("verifier_input_modes", {}),
        "page_text_source": bundle.config.get("page_text_source"),
        "verifier_input_mode": bundle.config.get("verifier_input_mode", "text_only"),
        "evidence_source_policy": bundle.config.get("evidence_source_policy"),
        "failed_predictions": int(payload.get("failed_predictions") or 0),
        "missing_page_text_records": int(payload.get("missing_page_text_records") or 0),
        "missing_page_image_records": int(payload.get("missing_page_image_records") or 0),
        "per_label": payload.get("per_label", {}),
        "confusion_matrix": payload.get("confusion_matrix", {}),
        "label_distribution": payload.get("label_distribution", {}),
        "prediction_distribution": payload.get("prediction_distribution", {}),
    }


def _resolve_official_subtask2_per_language(
    explicit_multilingual_run_id: str | None,
    allow_missing: bool,
    excluded_doc_ids: set[str] | None = None,
) -> tuple[dict[str, dict[str, Any] | None], dict[str, Any] | None]:
    multilingual_bundle = _find_subtask2_run(
        language="all",
        page_text_source="fitz_then_azure_di",
        verifier_input_mode="text_only",
        evidence_source_policy="no_manifest_excerpt",
        manifest_needle=None,
        run_id=explicit_multilingual_run_id,
        allow_missing=True,
    )
    if multilingual_bundle is not None:
        return (
            {language: _subtask2_language_summary(multilingual_bundle, language, excluded_doc_ids) for language in LANGUAGES},
            _subtask2_overall_summary(multilingual_bundle, excluded_doc_ids),
        )

    per_language = {
        language: _subtask2_language_summary(
            _find_subtask2_run(
                language=language,
                page_text_source="fitz_then_azure_di",
                verifier_input_mode="text_only",
                evidence_source_policy="no_manifest_excerpt",
                manifest_needle=None,
                run_id=None,
                allow_missing=allow_missing,
            ),
            language,
            excluded_doc_ids,
        )
        for language in LANGUAGES
    }
    return per_language, None


def _resolve_subtask2_variant_overall(
    *,
    run_id: str | None,
    verifier_input_mode: str,
    allow_missing: bool,
    excluded_doc_ids: set[str] | None = None,
    exemplars: str = "none",
) -> dict[str, Any] | None:
    bundle = _find_subtask2_run(
        language="all",
        page_text_source="fitz_then_azure_di",
        verifier_input_mode=verifier_input_mode,
        evidence_source_policy="no_manifest_excerpt",
        exemplars=exemplars,
        manifest_needle=None,
        run_id=run_id,
        allow_missing=allow_missing,
    )
    return _subtask2_overall_summary(bundle, excluded_doc_ids)


def _filtered_manifest_rows(path: Path, excluded_doc_ids: set[str]) -> list[dict[str, Any]]:
    return [
        row
        for row in _load_jsonl(path)
        if not _doc_id_is_excluded(row.get("doc_id"), excluded_doc_ids)
    ]


def _dataset_audit_payload(excluded_doc_ids: set[str]) -> dict[str, Any]:
    per_language: dict[str, dict[str, Any]] = {}
    for language in LANGUAGES:
        language_dir = settings.regcom_task1_by_language_manifests_dir / language
        subtask1_rows = _filtered_manifest_rows(language_dir / "subtask1_test.jsonl", excluded_doc_ids)
        subtask2_rows = _filtered_manifest_rows(language_dir / "subtask2_test.jsonl", excluded_doc_ids)
        doc_ids = {
            str(row.get("doc_id") or "")
            for row in [*subtask1_rows, *subtask2_rows]
            if row.get("doc_id")
        }
        labels = Counter(str(row.get("label") or "") for row in subtask2_rows)
        per_language[language] = {
            "test_docs": len(doc_ids),
            "subtask1_metrics": len(subtask1_rows),
            "subtask2_records": len(subtask2_rows),
            "subtask2_yes": labels.get("yes", 0),
            "subtask2_partial": labels.get("yes but not complete", 0),
            "subtask2_no": labels.get("no", 0),
        }
    return {
        "excluded_doc_ids": sorted(excluded_doc_ids),
        "per_language": per_language,
        "overall": {
            "test_docs": sum(payload["test_docs"] for payload in per_language.values()),
            "subtask1_metrics": sum(payload["subtask1_metrics"] for payload in per_language.values()),
            "subtask2_records": sum(payload["subtask2_records"] for payload in per_language.values()),
            "subtask2_yes": sum(payload["subtask2_yes"] for payload in per_language.values()),
            "subtask2_partial": sum(payload["subtask2_partial"] for payload in per_language.values()),
            "subtask2_no": sum(payload["subtask2_no"] for payload in per_language.values()),
        },
    }


def _count_with_pct(count: int, total: int) -> str:
    if total <= 0:
        return f"{count} (--\\%)"
    return f"{count} ({(count / total) * 100:.0f}\\%)"


def _render_dataset_audit_table(payload: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Language & Test docs & ST1 metrics & ST2 records & ST2 yes & ST2 partial & ST2 no \\",
        r"\midrule",
    ]
    for language in LANGUAGES:
        row = payload.get("per_language", {}).get(language, {})
        st2_records = int(row.get("subtask2_records") or 0)
        lines.append(
            f"{_tex_escape(language.title())} & "
            f"{int(row.get('test_docs') or 0)} & "
            f"{int(row.get('subtask1_metrics') or 0)} & "
            f"{st2_records} & "
            f"{_count_with_pct(int(row.get('subtask2_yes') or 0), st2_records)} & "
            f"{_count_with_pct(int(row.get('subtask2_partial') or 0), st2_records)} & "
            f"{_count_with_pct(int(row.get('subtask2_no') or 0), st2_records)} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_main_results_table(
    subtask1_official: dict[str, dict[str, Any] | None],
    subtask2_official: dict[str, dict[str, Any] | None],
) -> str:
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Language & \multicolumn{3}{c}{Subtask 1} & \multicolumn{2}{c}{Subtask 2} \\",
        r" & $P$ & $R$ & $\mathrm{F}_1$ & Macro-$\mathrm{F}_1$ & Acc. \\",
        r"\midrule",
    ]
    for language in LANGUAGES:
        st1 = subtask1_official.get(language)
        st2 = subtask2_official.get(language)
        lines.append(
            f"{_tex_escape(language.title())} & "
            f"{_pct(st1.get('precision') if st1 else None)} & "
            f"{_pct(st1.get('recall') if st1 else None)} & "
            f"{_pct(st1.get('f1') if st1 else None)} & "
            f"{_pct(st2.get('f1') if st2 else None)} & "
            f"{_pct(st2.get('accuracy') if st2 else None)} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_strict_split_table(
    subtask1_official_english: dict[str, Any] | None,
    subtask1_strict: dict[str, Any] | None,
    subtask2_official_english: dict[str, Any] | None,
    subtask2_strict: dict[str, Any] | None,
) -> str:
    rows = [
        (
            "Official English test",
            subtask1_official_english.get("documents") if subtask1_official_english else None,
            subtask1_official_english.get("f1") if subtask1_official_english else None,
            subtask2_official_english.get("records") if subtask2_official_english else None,
            subtask2_official_english.get("f1") if subtask2_official_english else None,
            subtask2_official_english.get("accuracy") if subtask2_official_english else None,
        ),
        (
            "Document-disjoint strict split",
            subtask1_strict.get("documents") if subtask1_strict else None,
            subtask1_strict.get("f1") if subtask1_strict else None,
            subtask2_strict.get("records") if subtask2_strict else None,
            subtask2_strict.get("f1") if subtask2_strict else None,
            subtask2_strict.get("accuracy") if subtask2_strict else None,
        ),
    ]
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"English setup & ST1 docs & ST1 $\mathrm{F}_1$ & ST2 records & ST2 Macro-$\mathrm{F}_1$ & ST2 Acc. \\",
        r"\midrule",
    ]
    for label, st1_docs, st1_f1, st2_records, st2_f1, st2_acc in rows:
        lines.append(
            f"{_tex_escape(label)} & "
            f"{'--' if st1_docs is None else st1_docs} & "
            f"{_pct(st1_f1)} & "
            f"{'--' if st2_records is None else st2_records} & "
            f"{_pct(st2_f1)} & "
            f"{_pct(st2_acc)} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_ablation_table(
    subtask1_default: dict[str, Any] | None,
    subtask1_narrow: dict[str, Any] | None,
    subtask1_wide: dict[str, Any] | None,
    subtask2_variants: dict[str, dict[str, Any] | None],
) -> str:
    text_only = subtask2_variants.get("text_only")
    image_only = subtask2_variants.get("image_only")
    text_plus_image = subtask2_variants.get("text_plus_image")
    rows = [
        (
            "1",
            "1 section / 6 pages",
            subtask1_narrow.get("precision") if subtask1_narrow else None,
            subtask1_narrow.get("recall") if subtask1_narrow else None,
            subtask1_narrow.get("f1") if subtask1_narrow else None,
            None,
        ),
        (
            "1",
            "default 3 sections / 12 pages",
            subtask1_default.get("precision") if subtask1_default else None,
            subtask1_default.get("recall") if subtask1_default else None,
            subtask1_default.get("f1") if subtask1_default else None,
            None,
        ),
        (
            "1",
            "5 sections / 20 pages",
            subtask1_wide.get("precision") if subtask1_wide else None,
            subtask1_wide.get("recall") if subtask1_wide else None,
            subtask1_wide.get("f1") if subtask1_wide else None,
            None,
        ),
        (
            "2",
            "text-only page evidence",
            text_only.get("precision") if text_only else None,
            text_only.get("recall") if text_only else None,
            text_only.get("f1") if text_only else None,
            text_only.get("accuracy") if text_only else None,
        ),
        (
            "2",
            "whole-page image",
            image_only.get("precision") if image_only else None,
            image_only.get("recall") if image_only else None,
            image_only.get("f1") if image_only else None,
            image_only.get("accuracy") if image_only else None,
        ),
        (
            "2",
            "page text + whole-page image",
            text_plus_image.get("precision") if text_plus_image else None,
            text_plus_image.get("recall") if text_plus_image else None,
            text_plus_image.get("f1") if text_plus_image else None,
            text_plus_image.get("accuracy") if text_plus_image else None,
        ),
    ]
    lines = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Subtask & Setting & $P$ & $R$ & Macro-$\mathrm{F}_1$ & Acc. \\",
        r"\midrule",
    ]
    for subtask, setting, precision, recall, f1, accuracy in rows:
        lines.append(
            f"{subtask} & "
            f"{_tex_escape(setting)} & "
            f"{_pct(precision)} & "
            f"{_pct(recall)} & "
            f"{_pct(f1)} & "
            f"{_pct(accuracy)} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_subtask2_verifier_comparison_table(
    variants: dict[str, dict[str, Any] | None],
) -> str:
    rows = [
        ("Text-only", "PyMuPDF text, Azure DI fallback", variants.get("text_only")),
        ("Image-only", "Rendered full page", variants.get("image_only")),
        ("Text + image", "Page text and rendered full page", variants.get("text_plus_image")),
    ]
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Verifier input & Evidence source & Records & $P$ & $R$ & Macro-$\mathrm{F}_1$ & Acc. & Missing \\",
        r"\midrule",
    ]
    for label, evidence, summary in rows:
        missing_text = summary.get("missing_page_text_records") if summary else None
        missing_image = summary.get("missing_page_image_records") if summary else None
        missing_parts: list[str] = []
        if missing_text is not None:
            missing_parts.append(f"txt {missing_text}")
        if missing_image is not None and missing_image > 0:
            missing_parts.append(f"img {missing_image}")
        missing = ", ".join(missing_parts) if missing_parts else "--"
        lines.append(
            f"{_tex_escape(label)} & "
            f"{_tex_escape(evidence)} & "
            f"{'--' if summary is None else summary.get('records')} & "
            f"{_pct(summary.get('precision') if summary else None)} & "
            f"{_pct(summary.get('recall') if summary else None)} & "
            f"{_pct(summary.get('f1') if summary else None)} & "
            f"{_pct(summary.get('accuracy') if summary else None)} & "
            f"{_tex_escape(missing)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _subtask2_label_display(label: str) -> str:
    labels = {
        "no": "No",
        "yes but not complete": "Partial",
        "yes": "Yes",
    }
    return labels.get(label, label)


def _render_subtask2_label_diagnostics_table(summary: dict[str, Any] | None) -> str:
    per_label = summary.get("per_label", {}) if summary else {}
    confusion = summary.get("confusion_matrix", {}) if summary else {}
    confusion_labels = [str(label) for label in confusion.get("labels", [])]
    matrix = confusion.get("matrix", []) if isinstance(confusion.get("matrix"), list) else []
    confusion_rows: dict[str, dict[str, int]] = {}
    for row_index, true_label in enumerate(confusion_labels):
        row_values = matrix[row_index] if row_index < len(matrix) and isinstance(matrix[row_index], list) else []
        confusion_rows[true_label] = {
            predicted_label: int(row_values[col_index]) if col_index < len(row_values) else 0
            for col_index, predicted_label in enumerate(confusion_labels)
        }

    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Gold label & Support & $P$ & $R$ & $\mathrm{F}_1$ & Pred. no & Pred. partial & Pred. yes \\",
        r"\midrule",
    ]
    for label in SUBTASK2_LABELS:
        label_payload = per_label.get(label, {}) if isinstance(per_label, dict) else {}
        row = confusion_rows.get(label, {})
        lines.append(
            f"{_tex_escape(_subtask2_label_display(label))} & "
            f"{int(label_payload.get('support') or 0)} & "
            f"{_pct(_float_or_none(label_payload.get('precision')))} & "
            f"{_pct(_float_or_none(label_payload.get('recall')))} & "
            f"{_pct(_float_or_none(label_payload.get('f1')))} & "
            f"{row.get('no', 0)} & "
            f"{row.get('yes but not complete', 0)} & "
            f"{row.get('yes', 0)} \\\\" 
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _focused_run_scope(summary: dict[str, Any] | None) -> str:
    if summary is None:
        return "--"
    if "vlm_balanced_v1" in str(summary.get("manifest_path") or ""):
        return "Official English balanced subset"
    if summary.get("documents") == 9 and summary.get("metrics") == 74:
        return "Official English test"
    return "Official English subset"


def _render_vlm_subset_table(
    reference: dict[str, Any] | None,
    guided: dict[str, Any] | None,
) -> str:
    rows = [
        (
            "Lexical ToC reference",
            reference,
        ),
        (
            "Intended VLM-guided profile",
            guided,
        ),
    ]
    lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Setting & Run scope & Docs & Metrics & $P$ & $R$ & $\mathrm{F}_1$ \\",
        r"\midrule",
    ]
    for label, summary in rows:
        lines.append(
            f"{_tex_escape(label)} & "
            f"{_tex_escape(_focused_run_scope(summary))} & "
            f"{'--' if summary is None else summary.get('documents')} & "
            f"{'--' if summary is None else summary.get('metrics')} & "
            f"{_pct(summary.get('precision') if summary else None)} & "
            f"{_pct(summary.get('recall') if summary else None)} & "
            f"{_pct(summary.get('f1') if summary else None)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _toc_source_label(document: dict[str, Any]) -> str:
    selection = document.get("toc_selection") if isinstance(document.get("toc_selection"), dict) else {}
    selected_source = str(selection.get("selected_source") or "")
    labels = {
        "lexicon_verified_by_vlm": "lex+VLM",
        "vlm_fallback": "VLM fallback",
        "lexicon_rescue_after_vlm_empty": "lex rescue",
        "no_toc_found": "no ToC",
        "lexicon": "lexicon",
        "vlm": "VLM",
    }
    if selected_source in labels:
        return labels[selected_source]
    if int(document.get("toc_entry_count") or 0) == 0:
        return "no ToC"
    return "ToC"


def _toc_source_by_cid(bundle: RunBundle | None) -> dict[str, str]:
    if bundle is None:
        return {}
    sources: dict[str, str] = {}
    for document in bundle.results.get("documents", []):
        cid = str(document.get("cid") or document.get("doc_id") or "")
        sources[cid] = _toc_source_label(document)
    return sources


def _render_vlm_diagnostics_table(reference: RunBundle | None, guided: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> str:
    paired = _aligned_subtask1_metrics(reference, guided, excluded_doc_ids)
    slices = [
        ("All paired metrics", paired),
        ("Non-empty gold", [pair for pair in paired if _metric_has_gold(pair[0])]),
        ("Empty gold", [pair for pair in paired if not _metric_has_gold(pair[0])]),
    ]
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Slice & Metrics & Empty & Lex. $P$ & Lex. $R$ & Lex. $\mathrm{F}_1$ & VLM $P$ & VLM $R$ & VLM $\mathrm{F}_1$ \\",
        r"\midrule",
    ]
    for label, rows in slices:
        reference_macro = _macro_from_metric_rows([reference_row for reference_row, _ in rows])
        guided_macro = _macro_from_metric_rows([guided_row for _, guided_row in rows])
        lines.append(
            f"{_tex_escape(label)} & "
            f"{len(rows)} & "
            f"{sum(1 for reference_row, _ in rows if not _metric_has_gold(reference_row))} & "
            f"{_pct(reference_macro.get('precision'))} & "
            f"{_pct(reference_macro.get('recall'))} & "
            f"{_pct(reference_macro.get('f1'))} & "
            f"{_pct(guided_macro.get('precision'))} & "
            f"{_pct(guided_macro.get('recall'))} & "
            f"{_pct(guided_macro.get('f1'))} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_vlm_document_breakdown_table(reference: RunBundle | None, guided: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> str:
    paired = _aligned_subtask1_metrics(reference, guided, excluded_doc_ids)
    by_cid: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for reference_row, guided_row in paired:
        by_cid.setdefault(str(reference_row.get("cid") or guided_row.get("cid") or ""), []).append((reference_row, guided_row))
    toc_sources = _toc_source_by_cid(guided)

    lines = [
        r"\begin{tabular}{lrrrrrl}",
        r"\toprule",
        r"Document & Metrics & Non-empty & Lex. $\mathrm{F}_1$ & VLM $\mathrm{F}_1$ & $\Delta$ & ToC source \\",
        r"\midrule",
    ]
    for cid, rows in by_cid.items():
        reference_macro = _macro_from_metric_rows([reference_row for reference_row, _ in rows])
        guided_macro = _macro_from_metric_rows([guided_row for _, guided_row in rows])
        reference_f1 = reference_macro.get("f1")
        guided_f1 = guided_macro.get("f1")
        delta = None if reference_f1 is None or guided_f1 is None else guided_f1 - reference_f1
        toc_source = toc_sources.get(cid, "--")
        lines.append(
            f"{_tex_escape(cid)} & "
            f"{len(rows)} & "
            f"{sum(1 for reference_row, _ in rows if _metric_has_gold(reference_row))} & "
            f"{_pct(reference_f1)} & "
            f"{_pct(guided_f1)} & "
            f"{_delta_pct(delta)} & "
            f"{_tex_escape(toc_source)} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_vlm_pairing_table(reference: RunBundle | None, guided: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> str:
    paired = _aligned_subtask1_metrics(reference, guided, excluded_doc_ids)
    deltas = [float(guided_row.get("scores", {}).get("f1") or 0.0) - float(reference_row.get("scores", {}).get("f1") or 0.0) for reference_row, guided_row in paired]
    tolerance = 1e-12
    improved = sum(1 for delta in deltas if delta > tolerance)
    tied = sum(1 for delta in deltas if abs(delta) <= tolerance)
    worse = sum(1 for delta in deltas if delta < -tolerance)
    mean_delta = None if not deltas else sum(deltas) / len(deltas)
    rows = [
        ("Paired metrics", str(len(deltas))),
        ("Improved", str(improved)),
        ("Tied", str(tied)),
        ("Worse", str(worse)),
        ("Mean Delta F1", _delta_pct(mean_delta)),
    ]
    lines = [
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Statistic & Value \\",
        r"\midrule",
    ]
    for label, value in rows:
        lines.append(f"{_tex_escape(label)} & {value} " + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _as_page_list(value: Any) -> list[int]:
    pages: list[int] = []
    if not isinstance(value, list):
        return pages
    for item in value:
        try:
            page = int(item)
        except (TypeError, ValueError):
            continue
        pages.append(page)
    return pages


def _nearest_page_distance(predicted_pages: list[int], gold_pages: list[int]) -> int | None:
    if not predicted_pages or not gold_pages:
        return None
    return min(abs(predicted_page - gold_page) for predicted_page in predicted_pages for gold_page in gold_pages)


def _graded_evidence_score(distance: int | None) -> float:
    if distance is None:
        return 0.0
    if distance == 0:
        return 1.0
    if distance <= 1:
        return 0.75
    if distance <= 3:
        return 0.5
    return 0.0


def _median(values: list[int]) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    midpoint = len(sorted_values) // 2
    if len(sorted_values) % 2:
        return float(sorted_values[midpoint])
    return (sorted_values[midpoint - 1] + sorted_values[midpoint]) / 2.0


def _toc_span_ids_for_page(toc_entries: list[dict[str, Any]], page: int) -> set[tuple[int, int, str]]:
    span_ids: set[tuple[int, int, str]] = set()
    for entry in toc_entries:
        try:
            start = int(entry.get("pdf_page_start"))
            end = int(entry.get("pdf_page_end"))
        except (TypeError, ValueError):
            continue
        if start <= page <= end:
            span_ids.add((start, end, str(entry.get("title") or "")))
    return span_ids


def _same_toc_section_hit(row: dict[str, Any], predicted_pages: list[int], gold_pages: list[int]) -> tuple[bool, bool]:
    toc_entries = row.get("_document_toc_entries")
    if not isinstance(toc_entries, list) or not toc_entries:
        return False, False
    gold_sections: set[tuple[int, int, str]] = set()
    for gold_page in gold_pages:
        gold_sections.update(_toc_span_ids_for_page(toc_entries, gold_page))
    if not gold_sections:
        return False, False
    predicted_sections: set[tuple[int, int, str]] = set()
    for predicted_page in predicted_pages:
        predicted_sections.update(_toc_span_ids_for_page(toc_entries, predicted_page))
    return bool(gold_sections & predicted_sections), True


def _near_miss_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    non_empty_rows = [row for row in rows if _metric_has_gold(row)]
    distances: list[int] = []
    near_at_1 = 0
    near_at_3 = 0
    exact_hits = 0
    no_prediction_metrics = 0
    section_hits = 0
    section_gold_covered = 0
    graded_scores: list[float] = []

    for row in non_empty_rows:
        gold_pages = _as_page_list(row.get("gold_pages"))
        predicted_pages = _as_page_list(row.get("predicted_pages"))
        distance = _nearest_page_distance(predicted_pages, gold_pages)
        if distance is None:
            no_prediction_metrics += 1
        else:
            distances.append(distance)
            exact_hits += int(distance == 0)
            near_at_1 += int(distance <= 1)
            near_at_3 += int(distance <= 3)
        graded_scores.append(_graded_evidence_score(distance))
        section_hit, section_covered = _same_toc_section_hit(row, predicted_pages, gold_pages)
        section_hits += int(section_hit)
        section_gold_covered += int(section_covered)

    denominator = len(non_empty_rows)
    macro = _macro_from_metric_rows(non_empty_rows)
    return {
        "metrics": denominator,
        "metrics_with_predictions": len(distances),
        "no_prediction_metrics": no_prediction_metrics,
        "exact_f1": macro.get("f1"),
        "exact_hit_rate": None if denominator == 0 else exact_hits / denominator,
        "near_at_1": None if denominator == 0 else near_at_1 / denominator,
        "near_at_3": None if denominator == 0 else near_at_3 / denominator,
        "median_distance": _median(distances),
        "mean_distance": None if not distances else sum(distances) / len(distances),
        "graded_score": None if denominator == 0 else sum(graded_scores) / denominator,
        "section_hit_rate": None if denominator == 0 else section_hits / denominator,
        "section_gold_coverage": None if denominator == 0 else section_gold_covered / denominator,
    }


def _vlm_near_miss_payload(reference: RunBundle | None, guided: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> dict[str, Any]:
    paired = _aligned_subtask1_metrics(reference, guided, excluded_doc_ids)
    reference_rows = [reference_row for reference_row, _ in paired]
    guided_rows = [guided_row for _, guided_row in paired]
    return {
        "definition": {
            "scope": "paired non-empty-gold Subtask 1 metrics",
            "near_at_1": "nearest predicted page is within 1 page of any gold page",
            "near_at_3": "nearest predicted page is within 3 pages of any gold page",
            "graded_score": "exact=1.0, within_1=0.75, within_3=0.5, otherwise_or_no_prediction=0.0",
            "section_hit_rate": "any predicted page and any gold page fall in the same derived ToC span; coverage reports gold-page ToC-span availability",
        },
        "reference": _near_miss_summary(reference_rows),
        "vlm_guided": _near_miss_summary(guided_rows),
    }


def _distance_fmt(value: float | None) -> str:
    if value is None:
        return "--"
    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.1f}"


def _render_vlm_near_miss_table(reference: RunBundle | None, guided: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> str:
    payload = _vlm_near_miss_payload(reference, guided, excluded_doc_ids)
    rows = [
        ("Lexical ToC reference", payload["reference"]),
        ("Intended VLM-guided profile", payload["vlm_guided"]),
    ]
    lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Setting & Metrics & Exact $\mathrm{F}_1$ & Near@1 & Near@3 & Med. dist. & Graded & Sec. hit / cov. \\",
        r"\midrule",
    ]
    for label, summary in rows:
        section_hit = _pct(summary.get("section_hit_rate"))
        section_coverage = _pct(summary.get("section_gold_coverage"))
        lines.append(
            f"{_tex_escape(label)} & "
            f"{summary.get('metrics')} & "
            f"{_pct(summary.get('exact_f1'))} & "
            f"{_pct(summary.get('near_at_1'))} & "
            f"{_pct(summary.get('near_at_3'))} & "
            f"{_distance_fmt(summary.get('median_distance'))} & "
            f"{_pct(summary.get('graded_score'))} & "
            f"{section_hit} / {section_coverage} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _vlm_diagnostics_from_pairs(paired: list[tuple[dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    deltas = [float(guided_row.get("scores", {}).get("f1") or 0.0) - float(reference_row.get("scores", {}).get("f1") or 0.0) for reference_row, guided_row in paired]
    return {
        "paired_metrics": len(paired),
        "non_empty_gold_metrics": sum(1 for reference_row, _ in paired if _metric_has_gold(reference_row)),
        "empty_gold_metrics": sum(1 for reference_row, _ in paired if not _metric_has_gold(reference_row)),
        "improved_metrics": sum(1 for delta in deltas if delta > 1e-12),
        "tied_metrics": sum(1 for delta in deltas if abs(delta) <= 1e-12),
        "worse_metrics": sum(1 for delta in deltas if delta < -1e-12),
        "mean_f1_delta": None if not deltas else sum(deltas) / len(deltas),
    }


def _vlm_diagnostics_payload(reference: RunBundle | None, guided: RunBundle | None, excluded_doc_ids: set[str] | None = None) -> dict[str, Any]:
    return _vlm_diagnostics_from_pairs(_aligned_subtask1_metrics(reference, guided, excluded_doc_ids))


def _vlm_near_miss_definition() -> dict[str, str]:
    return {
        "scope": "paired non-empty-gold Subtask 1 metrics",
        "near_at_1": "nearest predicted page is within 1 page of any gold page",
        "near_at_3": "nearest predicted page is within 3 pages of any gold page",
        "graded_score": "exact=1.0, within_1=0.75, within_3=0.5, otherwise_or_no_prediction=0.0",
        "section_hit_rate": "any predicted page and any gold page fall in the same derived ToC span; coverage reports gold-page ToC-span availability",
    }


def _vlm_multilingual_payload(
    reference_bundles: dict[str, RunBundle | None],
    guided_bundles: dict[str, RunBundle | None],
    excluded_doc_ids: set[str] | None = None,
) -> dict[str, Any]:
    excluded_doc_ids = excluded_doc_ids or set()
    source_alignment_anomalies = _load_source_alignment_anomalies()
    per_language: dict[str, dict[str, Any]] = {}
    all_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    paired_languages: list[str] = []

    for language in LANGUAGES:
        reference_bundle = reference_bundles.get(language)
        guided_bundle = guided_bundles.get(language)
        pairs = _aligned_subtask1_metrics(reference_bundle, guided_bundle, excluded_doc_ids)
        if pairs:
            paired_languages.append(language)
            all_pairs.extend(pairs)
        reference_rows = [reference_row for reference_row, _ in pairs]
        guided_rows = [guided_row for _, guided_row in pairs]
        per_language[language] = {
            "reference": _subtask1_summary(reference_bundle, excluded_doc_ids),
            "vlm_guided": _subtask1_summary(guided_bundle, excluded_doc_ids),
            "paired_metrics": len(pairs),
            "diagnostics": _vlm_diagnostics_from_pairs(pairs),
            "source_alignment_anomalies": _source_alignment_anomaly_summary(
                source_alignment_anomalies,
                guided_rows,
                language=language,
            ),
            "near_miss": {
                "definition": _vlm_near_miss_definition(),
                "reference": _near_miss_summary(reference_rows),
                "vlm_guided": _near_miss_summary(guided_rows),
            },
        }

    all_reference_rows = [reference_row for reference_row, _ in all_pairs]
    all_guided_rows = [guided_row for _, guided_row in all_pairs]
    overall = {
        "languages": len(paired_languages),
        "language_order": paired_languages,
        "documents": sum(
            int((per_language[language].get("vlm_guided") or {}).get("documents") or 0)
            for language in paired_languages
        ),
        "paired_metrics": len(all_pairs),
        "reference_macro": _macro_from_metric_rows(all_reference_rows),
        "vlm_guided_macro": _macro_from_metric_rows(all_guided_rows),
        "diagnostics": _vlm_diagnostics_from_pairs(all_pairs),
        "source_alignment_anomalies": _source_alignment_anomaly_summary(
            source_alignment_anomalies,
            all_guided_rows,
        ),
        "near_miss": {
            "definition": _vlm_near_miss_definition(),
            "reference": _near_miss_summary(all_reference_rows),
            "vlm_guided": _near_miss_summary(all_guided_rows),
        },
    }
    return {"per_language": per_language, "overall": overall}


def _value_delta(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return right - left


def _value_with_delta(value: float | None, delta: float | None) -> str:
    if value is None:
        return "--"
    return f"{_pct(value)} ({_delta_pct(delta)})"


def _render_vlm_multilingual_summary_table(payload: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{$\mathrm{F}_1$} & \multicolumn{2}{c}{Non-empty $\mathrm{F}_1$} & \multicolumn{2}{c}{Near@1} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Language & Docs & Metrics & Lex. & VLM & Lex. & VLM & Lex. & VLM \\",
        r"\midrule",
    ]
    for language in LANGUAGES:
        language_payload = payload.get("per_language", {}).get(language, {})
        reference = language_payload.get("reference") or {}
        guided = language_payload.get("vlm_guided") or {}
        near_miss = language_payload.get("near_miss") or {}
        reference_near = near_miss.get("reference") or {}
        guided_near = near_miss.get("vlm_guided") or {}
        reference_f1 = reference.get("f1")
        guided_f1 = guided.get("f1")
        lines.append(
            f"{_tex_escape(language.title())} & "
            f"{'--' if not guided else guided.get('documents')} & "
            f"{language_payload.get('paired_metrics') or '--'} & "
            f"{_pct(reference_f1)} & "
            f"{_pct(guided_f1)} & "
            f"{_pct(reference_near.get('exact_f1'))} & "
            f"{_pct(guided_near.get('exact_f1'))} & "
            f"{_pct(reference_near.get('near_at_1'))} & "
            f"{_pct(guided_near.get('near_at_1'))} \\\\"
        )

    overall = payload.get("overall") or {}
    reference_macro = overall.get("reference_macro") or {}
    guided_macro = overall.get("vlm_guided_macro") or {}
    reference_near = (overall.get("near_miss") or {}).get("reference") or {}
    guided_near = (overall.get("near_miss") or {}).get("vlm_guided") or {}
    lines.extend([r"\midrule"])
    lines.append(
        f"All paired & "
        f"{overall.get('documents') or '--'} & "
        f"{overall.get('paired_metrics') or '--'} & "
        f"{_pct(reference_macro.get('f1'))} & "
        f"{_pct(guided_macro.get('f1'))} & "
        f"{_pct(reference_near.get('exact_f1'))} & "
        f"{_pct(guided_near.get('exact_f1'))} & "
        f"{_pct(reference_near.get('near_at_1'))} & "
        f"{_pct(guided_near.get('near_at_1'))} \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _render_vlm_multilingual_near_miss_table(payload: dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Language & Metrics & Lex. exact & VLM exact & Lex. Near@3 & VLM Near@3 & VLM med. dist. \\",
        r"\midrule",
    ]
    for language in LANGUAGES:
        language_payload = payload.get("per_language", {}).get(language, {})
        near_miss = language_payload.get("near_miss") or {}
        reference_near = near_miss.get("reference") or {}
        guided_near = near_miss.get("vlm_guided") or {}
        lines.append(
            f"{_tex_escape(language.title())} & "
            f"{guided_near.get('metrics') or '--'} & "
            f"{_pct(reference_near.get('exact_f1'))} & "
            f"{_pct(guided_near.get('exact_f1'))} & "
            f"{_pct(reference_near.get('near_at_3'))} & "
            f"{_pct(guided_near.get('near_at_3'))} & "
            f"{_distance_fmt(guided_near.get('median_distance'))} \\\\"
        )
    overall = payload.get("overall") or {}
    reference_near = (overall.get("near_miss") or {}).get("reference") or {}
    guided_near = (overall.get("near_miss") or {}).get("vlm_guided") or {}
    lines.extend([r"\midrule"])
    lines.append(
        f"All paired & "
        f"{guided_near.get('metrics') or '--'} & "
        f"{_pct(reference_near.get('exact_f1'))} & "
        f"{_pct(guided_near.get('exact_f1'))} & "
        f"{_pct(reference_near.get('near_at_3'))} & "
        f"{_pct(guided_near.get('near_at_3'))} & "
        f"{_distance_fmt(guided_near.get('median_distance'))} \\\\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _paper_summary_payload(
    excluded_doc_ids: set[str],
    dataset_audit: dict[str, Any],
    subtask1_official: dict[str, dict[str, Any] | None],
    subtask1_strict: dict[str, Any] | None,
    subtask1_ablations: dict[str, dict[str, Any] | None],
    subtask1_vlm_subset: dict[str, dict[str, Any] | None],
    subtask1_vlm_diagnostics: dict[str, Any],
    subtask1_vlm_near_miss: dict[str, Any],
    subtask1_vlm_multilingual: dict[str, Any] | None,
    data_diagnostics: dict[str, Any],
    subtask2_official: dict[str, dict[str, Any] | None],
    subtask2_official_overall: dict[str, Any] | None,
    subtask2_strict: dict[str, Any] | None,
    subtask2_ablations: dict[str, dict[str, Any] | None],
    subtask2_verifier_comparison: dict[str, dict[str, Any] | None],
    subtask2_excerpt_diagnostic: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "exclusion_policy": {
            "excluded_doc_ids": sorted(excluded_doc_ids),
            "reason": "Verified source-alignment anomaly excluded from anomaly-filtered paper evaluation.",
        },
        "data_diagnostics": data_diagnostics,
        "dataset_audit": dataset_audit,
        "subtask1": {
            "official": subtask1_official,
            "strict_split": subtask1_strict,
            "ablations": subtask1_ablations,
            "vlm_subset": subtask1_vlm_subset,
            "vlm_diagnostics": subtask1_vlm_diagnostics,
            "vlm_near_miss": subtask1_vlm_near_miss,
            "vlm_multilingual": subtask1_vlm_multilingual,
        },
        "subtask2": {
            "official_per_language": subtask2_official,
            "official_overall": subtask2_official_overall,
            "strict_split": subtask2_strict,
            "ablations": subtask2_ablations,
            "verifier_comparison": subtask2_verifier_comparison,
            "excerpt_diagnostic": subtask2_excerpt_diagnostic,
        },
    }


def main() -> int:
    args = parse_args()
    allow_missing = args.allow_partial
    excluded_doc_ids = _parse_excluded_doc_ids(args.exclude_doc_ids)
    subtask1_vlm_reference_run_map = _parse_language_run_map(
        args.subtask1_vlm_reference_run_map,
        option_name="--subtask1-vlm-reference-run-map",
    )
    subtask1_vlm_guided_run_map = _parse_language_run_map(
        args.subtask1_vlm_guided_run_map,
        option_name="--subtask1-vlm-guided-run-map",
    )
    if args.subtask1_vlm_reference_run and "english" not in subtask1_vlm_reference_run_map:
        subtask1_vlm_reference_run_map["english"] = args.subtask1_vlm_reference_run
    if args.subtask1_vlm_guided_run and "english" not in subtask1_vlm_guided_run_map:
        subtask1_vlm_guided_run_map["english"] = args.subtask1_vlm_guided_run

    subtask1_official_bundles = {
        language: _find_subtask1_run(
            language,
            manifest_needle=None,
            max_sections=3,
            max_pages_per_section=12,
            allow_missing=allow_missing,
        )
        for language in LANGUAGES
    }
    if args.subtask1_official_english_run:
        subtask1_official_bundles["english"] = _find_run_by_id(
            args.subtask1_official_english_run,
            allow_missing=allow_missing,
        )
    subtask1_official = {
        language: _subtask1_summary(bundle, excluded_doc_ids)
        for language, bundle in subtask1_official_bundles.items()
    }
    subtask1_strict_bundle = (
        _find_run_by_id(args.subtask1_strict_run, allow_missing=allow_missing)
        if args.subtask1_strict_run
        else _find_subtask1_run(
            "english",
            manifest_needle=STRICT_SUBTASK1_MANIFEST,
            max_sections=3,
            max_pages_per_section=12,
            allow_missing=allow_missing,
        )
    )
    subtask1_strict = _subtask1_summary(
        subtask1_strict_bundle,
        excluded_doc_ids,
    )
    subtask1_ablations = {
        "default": subtask1_official.get("english"),
        "narrow": _subtask1_summary(
            _find_subtask1_run(
                "english",
                manifest_needle=None,
                max_sections=1,
                max_pages_per_section=6,
                allow_missing=allow_missing,
            ),
            excluded_doc_ids,
        ),
        "wide": _subtask1_summary(
            _find_subtask1_run(
                "english",
                manifest_needle=None,
                max_sections=5,
                max_pages_per_section=20,
                allow_missing=allow_missing,
            ),
            excluded_doc_ids,
        ),
    }
    subtask1_vlm_reference_bundle = (
        _find_run_by_id(subtask1_vlm_reference_run_map["english"], allow_missing=allow_missing)
        if "english" in subtask1_vlm_reference_run_map
        else None
    )
    subtask1_vlm_guided_bundle = (
        _find_run_by_id(subtask1_vlm_guided_run_map["english"], allow_missing=allow_missing)
        if "english" in subtask1_vlm_guided_run_map
        else None
    )
    subtask1_vlm_subset = {
        "reference": _subtask1_summary(subtask1_vlm_reference_bundle, excluded_doc_ids),
        "vlm_guided": _subtask1_summary(subtask1_vlm_guided_bundle, excluded_doc_ids),
    }
    subtask1_vlm_diagnostics = _vlm_diagnostics_payload(
        subtask1_vlm_reference_bundle,
        subtask1_vlm_guided_bundle,
        excluded_doc_ids,
    )
    subtask1_vlm_near_miss = _vlm_near_miss_payload(
        subtask1_vlm_reference_bundle,
        subtask1_vlm_guided_bundle,
        excluded_doc_ids,
    )
    subtask1_vlm_multilingual_reference_bundles = {
        language: (
            _find_run_by_id(subtask1_vlm_reference_run_map[language], allow_missing=allow_missing)
            if language in subtask1_vlm_reference_run_map
            else subtask1_official_bundles.get(language)
        )
        for language in LANGUAGES
        if language in subtask1_vlm_reference_run_map or language in subtask1_vlm_guided_run_map
    }
    subtask1_vlm_multilingual_guided_bundles = {
        language: (
            _find_run_by_id(subtask1_vlm_guided_run_map[language], allow_missing=allow_missing)
            if language in subtask1_vlm_guided_run_map
            else None
        )
        for language in LANGUAGES
        if language in subtask1_vlm_reference_run_map or language in subtask1_vlm_guided_run_map
    }
    subtask1_vlm_multilingual = (
        _vlm_multilingual_payload(
            subtask1_vlm_multilingual_reference_bundles,
            subtask1_vlm_multilingual_guided_bundles,
            excluded_doc_ids,
        )
        if subtask1_vlm_guided_run_map
        else None
    )

    subtask2_text_run_id = args.subtask2_text_run or args.subtask2_official_run
    subtask2_official, subtask2_official_overall = _resolve_official_subtask2_per_language(
        explicit_multilingual_run_id=subtask2_text_run_id,
        allow_missing=allow_missing,
        excluded_doc_ids=excluded_doc_ids,
    )
    subtask2_strict = _subtask2_language_summary(
        _find_subtask2_run(
            language="english",
            page_text_source="fitz_then_azure_di",
            verifier_input_mode="text_only",
            evidence_source_policy="no_manifest_excerpt",
            manifest_needle=STRICT_SUBTASK2_MANIFEST,
            run_id=args.subtask2_strict_run,
            allow_missing=allow_missing,
        ),
        "english",
        excluded_doc_ids,
    )
    subtask2_verifier_comparison = {
        "text_only": subtask2_official_overall or _resolve_subtask2_variant_overall(
            run_id=subtask2_text_run_id,
            verifier_input_mode="text_only",
            allow_missing=allow_missing,
            excluded_doc_ids=excluded_doc_ids,
        ),
        "image_only": _resolve_subtask2_variant_overall(
            run_id=args.subtask2_image_run,
            verifier_input_mode="image_only",
            allow_missing=allow_missing,
            excluded_doc_ids=excluded_doc_ids,
        ),
        "text_plus_image": _resolve_subtask2_variant_overall(
            run_id=args.subtask2_text_image_run,
            verifier_input_mode="text_plus_image",
            allow_missing=allow_missing,
            excluded_doc_ids=excluded_doc_ids,
        ),
    }
    subtask2_excerpt_diagnostic = _subtask2_language_summary(
        _find_subtask2_run(
            language="english",
            page_text_source="manifest_excerpt",
            verifier_input_mode="text_only",
            evidence_source_policy="manifest_excerpt_only",
            manifest_needle=None,
            run_id=args.subtask2_excerpt_run,
            allow_missing=True,
        ),
        "english",
        excluded_doc_ids,
    )
    subtask2_ablations = {
        "text_only": subtask2_verifier_comparison.get("text_only"),
        "image_only": subtask2_verifier_comparison.get("image_only"),
        "text_plus_image": subtask2_verifier_comparison.get("text_plus_image"),
        "excerpt_diagnostic": subtask2_excerpt_diagnostic,
    }

    paper_dir = args.paper_dir.resolve()
    tables_dir = paper_dir / "tables"
    figures_dir = paper_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    dataset_audit = _dataset_audit_payload(excluded_doc_ids)

    _write_text(
        tables_dir / "tab_dataset_audit.tex",
        _render_dataset_audit_table(dataset_audit),
    )

    _write_text(
        tables_dir / "tab_main_results.tex",
        _render_main_results_table(subtask1_official, subtask2_official),
    )
    _write_text(
        tables_dir / "tab_strict_split.tex",
        _render_strict_split_table(
            subtask1_official.get("english"),
            subtask1_strict,
            subtask2_official.get("english"),
            subtask2_strict,
        ),
    )
    _write_text(
        tables_dir / "tab_ablation_studies.tex",
        _render_ablation_table(
            subtask1_ablations.get("default"),
            subtask1_ablations.get("narrow"),
            subtask1_ablations.get("wide"),
            subtask2_verifier_comparison,
        ),
    )
    # The paper's Table 4 is emitted by scripts/reporting/export_subtask2_verifier_table.py,
    # which assembles the modality rows, the pre-registered few-shot rows, and the trivial
    # baselines on one record set. This variant keeps the per-run diagnostics (record counts,
    # missing text/image) that the paper table has no room for.
    _write_text(
        tables_dir / "tab_subtask2_verifier_variants.tex",
        _render_subtask2_verifier_comparison_table(subtask2_verifier_comparison),
    )
    _write_text(
        tables_dir / "tab_subtask2_label_diagnostics.tex",
        _render_subtask2_label_diagnostics_table(subtask2_verifier_comparison.get("text_only")),
    )
    if subtask1_vlm_subset.get("reference") is not None or subtask1_vlm_subset.get("vlm_guided") is not None:
        _write_text(
            tables_dir / "tab_vlm_subset.tex",
            _render_vlm_subset_table(
                subtask1_vlm_subset.get("reference"),
                subtask1_vlm_subset.get("vlm_guided"),
            ),
        )
        _write_text(
            tables_dir / "tab_vlm_gold_slices.tex",
            _render_vlm_diagnostics_table(
                subtask1_vlm_reference_bundle,
                subtask1_vlm_guided_bundle,
                excluded_doc_ids,
            ),
        )
        _write_text(
            tables_dir / "tab_vlm_document_breakdown.tex",
            _render_vlm_document_breakdown_table(
                subtask1_vlm_reference_bundle,
                subtask1_vlm_guided_bundle,
                excluded_doc_ids,
            ),
        )
        _write_text(
            tables_dir / "tab_vlm_pairing.tex",
            _render_vlm_pairing_table(
                subtask1_vlm_reference_bundle,
                subtask1_vlm_guided_bundle,
                excluded_doc_ids,
            ),
        )
        _write_text(
            tables_dir / "tab_vlm_near_miss.tex",
            _render_vlm_near_miss_table(
                subtask1_vlm_reference_bundle,
                subtask1_vlm_guided_bundle,
                excluded_doc_ids,
            ),
        )
    if subtask1_vlm_multilingual is not None:
        _write_text(
            tables_dir / "tab_vlm_multilingual_summary.tex",
            _render_vlm_multilingual_summary_table(subtask1_vlm_multilingual),
        )
        _write_text(
            tables_dir / "tab_vlm_multilingual_near_miss.tex",
            _render_vlm_multilingual_near_miss_table(subtask1_vlm_multilingual),
        )

    summary_payload = _paper_summary_payload(
        excluded_doc_ids=excluded_doc_ids,
        dataset_audit=dataset_audit,
        subtask1_official=subtask1_official,
        subtask1_strict=subtask1_strict,
        subtask1_ablations=subtask1_ablations,
        subtask1_vlm_subset=subtask1_vlm_subset,
        subtask1_vlm_diagnostics=subtask1_vlm_diagnostics,
        subtask1_vlm_near_miss=subtask1_vlm_near_miss,
        subtask1_vlm_multilingual=subtask1_vlm_multilingual,
        data_diagnostics={
            "source_alignment_anomalies": _load_source_alignment_anomalies(),
        },
        subtask2_official=subtask2_official,
        subtask2_official_overall=subtask2_official_overall,
        subtask2_strict=subtask2_strict,
        subtask2_ablations=subtask2_ablations,
        subtask2_verifier_comparison=subtask2_verifier_comparison,
        subtask2_excerpt_diagnostic=subtask2_excerpt_diagnostic,
    )
    _write_text(paper_dir / "tables" / "paper_metrics.json", json.dumps(summary_payload, ensure_ascii=False, indent=2))

    print(f"paper_dir={paper_dir}")
    print(f"excluded_doc_ids={','.join(sorted(excluded_doc_ids)) or '--'}")
    print(f"subtask1_languages={sum(1 for payload in subtask1_official.values() if payload is not None)}")
    print(f"subtask2_languages={sum(1 for payload in subtask2_official.values() if payload is not None)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())