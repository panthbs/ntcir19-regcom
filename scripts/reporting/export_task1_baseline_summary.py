#!/usr/bin/env python3
"""Flatten Task 1 baseline run artifacts into derived summary tables.

The output is designed for notebook-first analysis in E2. It converts the
nested `results.json` / `summary.json` run artifacts into stable CSV tables
under `data/derived/regcom/task1/baseline/<run_id>/` so downstream notebooks do
not need to parse the raw nested run JSON directly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import fmean
from typing import Any


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_BOOTSTRAP_REPO_ROOT, _BOOTSTRAP_REPO_ROOT / "research/core/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from config.settings import settings


METHOD_METADATA_FIELDS = [
    "pipeline_family",
    "method_label",
    "toc_locator_method",
    "toc_extractor_method",
    "toc_hierarchy_method",
    "section_reasoner_method",
    "candidate_expansion_method",
    "section_local_expansion_method",
    "fallback_method",
    "verifier_method",
    "model",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export flat Task 1 baseline summary tables from one run.")
    parser.add_argument("--run-id", help="Run identifier under data/runs/regcom/task1/.")
    parser.add_argument("--run-dir", type=Path, help="Explicit run directory containing config.json/results.json/summary.json.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.regcom_task1_baseline_dir,
        help="Directory under which the run-specific summary folder will be written.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    if args.run_dir is not None:
        candidate = args.run_dir.resolve()
    elif args.run_id:
        candidate = (settings.regcom_task1_runs_dir / args.run_id).resolve()
    else:
        candidates = sorted(
            path
            for pattern in ("task1_toc_*", "task1_vlm_toc_*")
            for path in settings.regcom_task1_runs_dir.glob(pattern)
            if path.is_dir()
        )
        if not candidates:
            raise FileNotFoundError(f"No Task 1 runs found under {settings.regcom_task1_runs_dir}")
        candidate = candidates[-1]

    required = [candidate / "config.json", candidate / "results.json", candidate / "summary.json"]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Run directory is missing required artifacts: {', '.join(missing)}")
    return candidate


def _page_scores(predicted_pages: list[int], gold_pages: list[int]) -> dict[str, float | int]:
    predicted = set(predicted_pages)
    gold = set(gold_pages)
    if not predicted and not gold:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}

    tp = len(predicted & gold)
    fp = len(predicted - gold)
    fn = len(gold - predicted)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}


def _mean(rows: list[dict[str, Any]], key: str) -> float:
    return float(fmean(row[key] for row in rows)) if rows else 0.0


def _unique_pages(pages: list[Any]) -> list[int]:
    unique_pages: list[int] = []
    seen_pages: set[int] = set()
    for page in pages:
        if not isinstance(page, int) or page in seen_pages:
            continue
        unique_pages.append(page)
        seen_pages.add(page)
    return unique_pages


def _nearest_page_distance(source_pages: list[int], gold_pages: list[int]) -> int | None:
    unique_source = _unique_pages(source_pages)
    unique_gold = _unique_pages(gold_pages)
    if not unique_source or not unique_gold:
        return None
    return min(abs(source_page - gold_page) for source_page in unique_source for gold_page in unique_gold)


def _scope_precision(scope_pages: list[int], gold_pages: list[int]) -> float | None:
    unique_scope = set(_unique_pages(scope_pages))
    unique_gold = set(_unique_pages(gold_pages))
    if not unique_scope:
        return None
    return len(unique_scope & unique_gold) / len(unique_scope)


def _method_metadata(config_payload: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        "pipeline_family": str(config_payload.get("pipeline_family") or "toc_first_retrieval"),
        "toc_locator_method": str(config_payload.get("toc_locator_method") or config_payload.get("locator_method") or "lexicon"),
        "toc_extractor_method": str(
            config_payload.get("toc_extractor_method") or config_payload.get("extractor_method") or "regex_block"
        ),
        "toc_hierarchy_method": str(
            config_payload.get("toc_hierarchy_method") or config_payload.get("hierarchy_method") or "numeric_prefix"
        ),
        "section_reasoner_method": str(config_payload.get("section_reasoner_method") or "heuristic_toc_title_match"),
        "candidate_expansion_method": str(config_payload.get("candidate_expansion_method") or "toc_section_window"),
        "section_local_expansion_method": str(config_payload.get("section_local_expansion_method") or "none"),
        "fallback_method": str(config_payload.get("fallback_method") or "full_document_lexical_search"),
        "verifier_method": str(config_payload.get("verifier_method") or config_payload.get("verifier") or "unknown"),
        "model": config_payload.get("model") or config_payload.get("verifier_model"),
    }

    method_label = config_payload.get("method_label")
    if method_label is None:
        is_default_baseline = (
            metadata["pipeline_family"] == "toc_first_retrieval"
            and metadata["toc_locator_method"] == "lexicon"
            and metadata["toc_extractor_method"] == "regex_block"
            and metadata["toc_hierarchy_method"] == "numeric_prefix"
            and metadata["section_reasoner_method"] == "heuristic_toc_title_match"
            and metadata["candidate_expansion_method"] == "toc_section_window"
            and metadata["fallback_method"] == "full_document_lexical_search"
            and metadata["verifier_method"] == "heuristic"
        )
        if is_default_baseline:
            method_label = "heuristic_toc_baseline"
        else:
            method_label = "__".join(
                [
                    metadata["toc_locator_method"],
                    metadata["section_reasoner_method"],
                    metadata["verifier_method"],
                ]
            )
    metadata["method_label"] = str(method_label)
    return metadata


def _shared_run_context(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": row.get("run_id"),
        "created_at": row.get("created_at"),
        "split": row.get("split"),
        "language": row.get("language"),
        **{field: row.get(field) for field in METHOD_METADATA_FIELDS},
    }


def _build_metric_rows(results_payload: dict[str, Any]) -> list[dict[str, Any]]:
    config = results_payload["config"]
    method_metadata = _method_metadata(config)
    metric_rows: list[dict[str, Any]] = []

    for document in results_payload.get("documents", []):
        toc_entry_count = int(document.get("toc_entry_count", 0) or 0)
        for metric in document.get("metrics", []):
            gold_pages = [int(page) for page in metric.get("gold_pages", [])]
            candidate_pages = [int(page) for page in metric.get("candidate_pages", [])]
            pre_expansion_candidate_pages = [int(page) for page in metric.get("pre_expansion_candidate_pages", [])]
            post_expansion_candidate_pages = [int(page) for page in metric.get("post_expansion_candidate_pages", [])]
            predicted_pages = [int(page) for page in metric.get("predicted_pages", [])]
            verifier_details = metric.get("verifier_details", [])
            section_local_details = metric.get("section_local_expansion_details") or {}
            search_scope = section_local_details.get("search_scope") or {}
            search_scope_pages = _unique_pages(search_scope.get("included_pages", []))
            seed_pages = _unique_pages(section_local_details.get("seed_pages", []))
            added_pages = _unique_pages(section_local_details.get("added_pages", []))
            candidate_scores = _page_scores(candidate_pages, gold_pages)
            final_scores = metric.get("scores") or _page_scores(predicted_pages, gold_pages)

            candidate_hit = candidate_scores["tp"] > 0
            final_hit = int(final_scores["tp"]) > 0
            exact_final_hit = set(predicted_pages) == set(gold_pages)
            if exact_final_hit:
                error_stage = "exact_final_hit"
            elif final_hit:
                error_stage = "partial_final_hit"
            elif candidate_hit:
                error_stage = "verifier_miss_after_candidate_hit"
            else:
                error_stage = "candidate_miss"

            best_detail = verifier_details[0] if verifier_details else {}
            selected_detail_count = sum(1 for detail in verifier_details if detail.get("decision"))
            candidate_section_titles = [section.get("title", "") for section in metric.get("candidate_sections", [])]
            row_method_metadata = dict(method_metadata)
            row_method_metadata["verifier_method"] = metric.get(
                "verifier_method",
                metric.get("verifier", row_method_metadata["verifier_method"]),
            )
            row_method_metadata["section_local_expansion_method"] = str(
                metric.get("section_local_expansion_method") or row_method_metadata["section_local_expansion_method"]
            )

            metric_rows.append(
                {
                    "run_id": config.get("run_id"),
                    "created_at": config.get("created_at"),
                    "split": config.get("split"),
                    "language": config.get("language"),
                    **row_method_metadata,
                    "verifier": metric.get("verifier", config.get("verifier")),
                    "doc_id": document.get("doc_id"),
                    "cid": document.get("cid"),
                    "pdf_path": document.get("pdf_path"),
                    "toc_entry_count": toc_entry_count,
                    "sid": metric.get("sid"),
                    "topic": metric.get("topic"),
                    "metric": metric.get("metric"),
                    "locator_source": metric.get("locator_source"),
                    "gold_page_count": len(gold_pages),
                    "candidate_page_count": len(candidate_pages),
                    "pre_expansion_candidate_page_count": len(pre_expansion_candidate_pages),
                    "post_expansion_candidate_page_count": len(post_expansion_candidate_pages),
                    "predicted_page_count": len(predicted_pages),
                    "candidate_hit": candidate_hit,
                    "candidate_full_recall": candidate_scores["fn"] == 0,
                    "candidate_precision": candidate_scores["precision"],
                    "candidate_recall": candidate_scores["recall"],
                    "candidate_f1": candidate_scores["f1"],
                    "final_hit": final_hit,
                    "exact_final_hit": exact_final_hit,
                    "precision": final_scores["precision"],
                    "recall": final_scores["recall"],
                    "f1": final_scores["f1"],
                    "final_precision": final_scores["precision"],
                    "final_recall": final_scores["recall"],
                    "final_f1": final_scores["f1"],
                    "tp": int(final_scores["tp"]),
                    "fp": int(final_scores["fp"]),
                    "fn": int(final_scores["fn"]),
                    "error_stage": error_stage,
                    "best_verifier_page": best_detail.get("page"),
                    "best_verifier_score": best_detail.get("score"),
                    "best_verifier_reason": best_detail.get("reason"),
                    "selected_verifier_detail_count": selected_detail_count,
                    "candidate_section_count": len(candidate_section_titles),
                    "section_local_expansion": metric.get("section_local_expansion", config.get("section_local_expansion", "none")),
                    "section_local_applied": bool(section_local_details.get("applied")),
                    "section_is_correct": section_local_details.get("section_is_correct"),
                    "estimated_offset_from_seed": section_local_details.get("estimated_offset_from_seed"),
                    "scope_page_count": len(search_scope_pages),
                    "scope_precision": _scope_precision(search_scope_pages, gold_pages),
                    "seed_page_count": len(seed_pages),
                    "added_page_count": len(added_pages),
                    "distance_candidate_to_nearest_gold": _nearest_page_distance(candidate_pages, gold_pages),
                    "distance_predicted_to_nearest_gold": _nearest_page_distance(predicted_pages, gold_pages),
                    "distance_seed_to_nearest_gold": _nearest_page_distance(seed_pages, gold_pages),
                    "section_local_overall_reason": section_local_details.get("overall_reason"),
                    "search_scope_reason": search_scope.get("reason"),
                    "candidate_section_titles_json": _json_text(candidate_section_titles),
                    "gold_pages_json": _json_text(gold_pages),
                    "candidate_pages_json": _json_text(candidate_pages),
                    "pre_expansion_candidate_pages_json": _json_text(pre_expansion_candidate_pages),
                    "post_expansion_candidate_pages_json": _json_text(post_expansion_candidate_pages),
                    "predicted_pages_json": _json_text(predicted_pages),
                    "seed_pages_json": _json_text(seed_pages),
                    "search_scope_pages_json": _json_text(search_scope_pages),
                    "added_pages_json": _json_text(added_pages),
                }
            )
    return metric_rows


def _build_macro_row(summary_payload: dict[str, Any], config_payload: dict[str, Any], metric_rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_count = len(metric_rows)
    toc_count = sum(1 for row in metric_rows if row["locator_source"] == "toc")
    fallback_count = sum(1 for row in metric_rows if row["locator_source"] == "full_document_fallback")
    method_metadata = _method_metadata(config_payload)
    return {
        "run_id": summary_payload.get("run_id"),
        "created_at": config_payload.get("created_at"),
        "split": summary_payload.get("split"),
        "language": summary_payload.get("language"),
        **method_metadata,
        "verifier": config_payload.get("verifier"),
        "documents": summary_payload.get("documents"),
        "metrics": summary_payload.get("metrics"),
        "macro_precision": summary_payload.get("macro", {}).get("precision", 0.0),
        "macro_recall": summary_payload.get("macro", {}).get("recall", 0.0),
        "macro_f1": summary_payload.get("macro", {}).get("f1", 0.0),
        "candidate_precision_mean": _mean(metric_rows, "candidate_precision"),
        "candidate_recall_mean": _mean(metric_rows, "candidate_recall"),
        "candidate_f1_mean": _mean(metric_rows, "candidate_f1"),
        "candidate_hit_rate": (sum(1 for row in metric_rows if row["candidate_hit"]) / metric_count) if metric_count else 0.0,
        "final_hit_rate": (sum(1 for row in metric_rows if row["final_hit"]) / metric_count) if metric_count else 0.0,
        "exact_final_hit_rate": (sum(1 for row in metric_rows if row["exact_final_hit"]) / metric_count) if metric_count else 0.0,
        "toc_metric_count": toc_count,
        "toc_metric_rate": (toc_count / metric_count) if metric_count else 0.0,
        "fallback_metric_count": fallback_count,
        "fallback_metric_rate": (fallback_count / metric_count) if metric_count else 0.0,
        "mean_candidate_pages": _mean(metric_rows, "candidate_page_count"),
        "mean_predicted_pages": _mean(metric_rows, "predicted_page_count"),
        "max_sections": config_payload.get("max_sections"),
        "max_pages_per_section": config_payload.get("max_pages_per_section"),
        "max_verified_pages": config_payload.get("max_verified_pages"),
    }


def _build_document_rows(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        grouped[str(row["doc_id"])] .append(row)

    document_rows: list[dict[str, Any]] = []
    for doc_id, rows in sorted(grouped.items()):
        metric_count = len(rows)
        toc_count = sum(1 for row in rows if row["locator_source"] == "toc")
        fallback_count = sum(1 for row in rows if row["locator_source"] == "full_document_fallback")
        top_error_stage, top_error_count = Counter(row["error_stage"] for row in rows).most_common(1)[0]
        first = rows[0]
        document_rows.append(
            {
                **_shared_run_context(first),
                "doc_id": first["doc_id"],
                "cid": first["cid"],
                "pdf_path": first["pdf_path"],
                "toc_entry_count": first["toc_entry_count"],
                "metric_count": metric_count,
                "macro_precision": _mean(rows, "final_precision"),
                "macro_recall": _mean(rows, "final_recall"),
                "macro_f1": _mean(rows, "final_f1"),
                "macro_candidate_precision": _mean(rows, "candidate_precision"),
                "macro_candidate_recall": _mean(rows, "candidate_recall"),
                "macro_candidate_f1": _mean(rows, "candidate_f1"),
                "macro_final_precision": _mean(rows, "final_precision"),
                "macro_final_recall": _mean(rows, "final_recall"),
                "macro_final_f1": _mean(rows, "final_f1"),
                "candidate_hit_rate": sum(1 for row in rows if row["candidate_hit"]) / metric_count,
                "final_hit_rate": sum(1 for row in rows if row["final_hit"]) / metric_count,
                "exact_final_hit_rate": sum(1 for row in rows if row["exact_final_hit"]) / metric_count,
                "toc_metric_count": toc_count,
                "toc_metric_rate": toc_count / metric_count,
                "fallback_metric_count": fallback_count,
                "fallback_metric_rate": fallback_count / metric_count,
                "mean_candidate_pages": _mean(rows, "candidate_page_count"),
                "mean_predicted_pages": _mean(rows, "predicted_page_count"),
                "dominant_error_stage": top_error_stage,
                "dominant_error_stage_count": top_error_count,
            }
        )
    return document_rows


def _build_locator_rows(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not metric_rows:
        return []

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in metric_rows:
        grouped[str(row["locator_source"])] .append(row)

    total = len(metric_rows)
    shared_context = _shared_run_context(metric_rows[0])
    locator_rows: list[dict[str, Any]] = []
    for locator_source, rows in sorted(grouped.items()):
        metric_count = len(rows)
        locator_rows.append(
            {
                **shared_context,
                "locator_source": locator_source,
                "metric_count": metric_count,
                "metric_rate": (metric_count / total) if total else 0.0,
                "candidate_precision_mean": _mean(rows, "candidate_precision"),
                "candidate_recall_mean": _mean(rows, "candidate_recall"),
                "candidate_f1_mean": _mean(rows, "candidate_f1"),
                "final_precision_mean": _mean(rows, "final_precision"),
                "final_recall_mean": _mean(rows, "final_recall"),
                "final_f1_mean": _mean(rows, "final_f1"),
                "candidate_hit_rate": sum(1 for row in rows if row["candidate_hit"]) / metric_count,
                "final_hit_rate": sum(1 for row in rows if row["final_hit"]) / metric_count,
                "exact_final_hit_rate": sum(1 for row in rows if row["exact_final_hit"]) / metric_count,
                "mean_candidate_pages": _mean(rows, "candidate_page_count"),
                "mean_predicted_pages": _mean(rows, "predicted_page_count"),
            }
        )
    return locator_rows


def _build_error_rows(metric_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not metric_rows:
        return []

    grouped_rows: list[dict[str, Any]] = []
    total = len(metric_rows)
    shared_context = _shared_run_context(metric_rows[0])

    overall_counter = Counter(str(row["error_stage"]) for row in metric_rows)
    for error_stage, count in sorted(overall_counter.items()):
        grouped_rows.append(
            {
                **shared_context,
                "scope": "overall",
                "scope_value": "all",
                "error_stage": error_stage,
                "metric_count": count,
                "metric_rate": (count / total) if total else 0.0,
            }
        )

    by_source: dict[str, Counter[str]] = defaultdict(Counter)
    for row in metric_rows:
        by_source[str(row["locator_source"])][str(row["error_stage"])] += 1

    for locator_source, counter in sorted(by_source.items()):
        source_total = sum(counter.values())
        for error_stage, count in sorted(counter.items()):
            grouped_rows.append(
                {
                    **shared_context,
                    "scope": "locator_source",
                    "scope_value": locator_source,
                    "error_stage": error_stage,
                    "metric_count": count,
                    "metric_rate": (count / source_total) if source_total else 0.0,
                }
            )
    return grouped_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fieldnames})


def main() -> int:
    args = parse_args()
    run_dir = _resolve_run_dir(args)
    config_payload = _load_json(run_dir / "config.json")
    summary_payload = _load_json(run_dir / "summary.json")
    results_payload = _load_json(run_dir / "results.json")

    metric_rows = _build_metric_rows(results_payload)
    macro_rows = [_build_macro_row(summary_payload, config_payload, metric_rows)]
    document_rows = _build_document_rows(metric_rows)
    locator_rows = _build_locator_rows(metric_rows)
    error_rows = _build_error_rows(metric_rows)

    output_dir = args.output_root.resolve() / str(summary_payload["run_id"])
    output_dir.mkdir(parents=True, exist_ok=True)

    macro_path = output_dir / "macro_summary.csv"
    document_path = output_dir / "document_summary.csv"
    metric_path = output_dir / "metric_details.csv"
    locator_path = output_dir / "locator_profile.csv"
    error_path = output_dir / "error_breakdown.csv"

    _write_csv(
        macro_path,
        [
            "run_id",
            "created_at",
            "split",
            "language",
            *METHOD_METADATA_FIELDS,
            "verifier",
            "documents",
            "metrics",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "candidate_precision_mean",
            "candidate_recall_mean",
            "candidate_f1_mean",
            "candidate_hit_rate",
            "final_hit_rate",
            "exact_final_hit_rate",
            "toc_metric_count",
            "toc_metric_rate",
            "fallback_metric_count",
            "fallback_metric_rate",
            "mean_candidate_pages",
            "mean_predicted_pages",
            "max_sections",
            "max_pages_per_section",
            "max_verified_pages",
        ],
        macro_rows,
    )
    _write_csv(
        document_path,
        [
            "run_id",
            "created_at",
            "split",
            "language",
            *METHOD_METADATA_FIELDS,
            "doc_id",
            "cid",
            "pdf_path",
            "toc_entry_count",
            "metric_count",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "macro_candidate_precision",
            "macro_candidate_recall",
            "macro_candidate_f1",
            "macro_final_precision",
            "macro_final_recall",
            "macro_final_f1",
            "candidate_hit_rate",
            "final_hit_rate",
            "exact_final_hit_rate",
            "toc_metric_count",
            "toc_metric_rate",
            "fallback_metric_count",
            "fallback_metric_rate",
            "mean_candidate_pages",
            "mean_predicted_pages",
            "dominant_error_stage",
            "dominant_error_stage_count",
        ],
        document_rows,
    )
    _write_csv(
        metric_path,
        [
            "run_id",
            "created_at",
            "split",
            "language",
            *METHOD_METADATA_FIELDS,
            "verifier",
            "doc_id",
            "cid",
            "pdf_path",
            "toc_entry_count",
            "sid",
            "topic",
            "metric",
            "locator_source",
            "gold_page_count",
            "candidate_page_count",
            "predicted_page_count",
            "candidate_hit",
            "candidate_full_recall",
            "candidate_precision",
            "candidate_recall",
            "candidate_f1",
            "pre_expansion_candidate_page_count",
            "post_expansion_candidate_page_count",
            "final_hit",
            "exact_final_hit",
            "precision",
            "recall",
            "f1",
            "final_precision",
            "final_recall",
            "final_f1",
            "tp",
            "fp",
            "fn",
            "error_stage",
            "best_verifier_page",
            "best_verifier_score",
            "best_verifier_reason",
            "selected_verifier_detail_count",
            "candidate_section_count",
            "section_local_expansion",
            "section_local_applied",
            "section_is_correct",
            "estimated_offset_from_seed",
            "scope_page_count",
            "scope_precision",
            "seed_page_count",
            "added_page_count",
            "distance_candidate_to_nearest_gold",
            "distance_predicted_to_nearest_gold",
            "distance_seed_to_nearest_gold",
            "section_local_overall_reason",
            "search_scope_reason",
            "candidate_section_titles_json",
            "gold_pages_json",
            "candidate_pages_json",
            "pre_expansion_candidate_pages_json",
            "post_expansion_candidate_pages_json",
            "predicted_pages_json",
            "seed_pages_json",
            "search_scope_pages_json",
            "added_pages_json",
        ],
        metric_rows,
    )
    _write_csv(
        locator_path,
        [
            "run_id",
            "created_at",
            "split",
            "language",
            *METHOD_METADATA_FIELDS,
            "locator_source",
            "metric_count",
            "metric_rate",
            "candidate_precision_mean",
            "candidate_recall_mean",
            "candidate_f1_mean",
            "final_precision_mean",
            "final_recall_mean",
            "final_f1_mean",
            "candidate_hit_rate",
            "final_hit_rate",
            "exact_final_hit_rate",
            "mean_candidate_pages",
            "mean_predicted_pages",
        ],
        locator_rows,
    )
    _write_csv(
        error_path,
        [
            "run_id",
            "created_at",
            "split",
            "language",
            *METHOD_METADATA_FIELDS,
            "scope",
            "scope_value",
            "error_stage",
            "metric_count",
            "metric_rate",
        ],
        error_rows,
    )

    method_metadata = _method_metadata(config_payload)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_id": summary_payload["run_id"],
        "method_metadata": method_metadata,
        "run_dir": str(run_dir),
        "source_files": {
            "config": str(run_dir / "config.json"),
            "results": str(run_dir / "results.json"),
            "summary": str(run_dir / "summary.json"),
        },
        "output_dir": str(output_dir),
        "outputs": {
            "macro_summary": str(macro_path),
            "document_summary": str(document_path),
            "metric_details": str(metric_path),
            "locator_profile": str(locator_path),
            "error_breakdown": str(error_path),
        },
    }
    (output_dir / "artifact_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"run_id={summary_payload['run_id']}")
    print(f"output_dir={output_dir}")
    print(f"metrics={len(metric_rows)} documents={len(document_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())