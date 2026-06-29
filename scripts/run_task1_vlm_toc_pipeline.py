#!/usr/bin/env python3
"""Run a VLM-guided RegCOM Task 1 retrieval pipeline from canonical manifests.

Pipeline:
    manifest -> configurable ToC pipeline -> VLM/heuristic section reasoner -> verifier -> run report

This runner is the proposal-side counterpart to the heuristic baseline runner. It is
designed so the bottleneck identified in E2 can be targeted directly: better ToC
grounding and better ToC section selection before page-level verification.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_BOOTSTRAP_REPO_ROOT, _BOOTSTRAP_REPO_ROOT / "research/core/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from config.settings import settings
from lsr.hierarchy.toc_pipeline import ToCPipeline

try:
    from _vlm_env import build_vlm_client
except ImportError:
    from research.regcom.scripts._vlm_env import build_vlm_client

try:
    from run_task1_toc_pipeline import (
        LANGUAGES,
        _expand_candidate_pages,
        _fallback_candidate_pages,
        _group_records_by_doc,
        _heuristic_verify,
        _load_manifest_records,
        _load_page_texts,
        _macro_average,
        _normalize_text,
        _normalize_toc_entries,
        _openai_vision_verify,
        _render_page_image,
        _resolve_path,
        _resolve_verifier_runtime,
        _sanitize_cache_component,
        _similarity,
        _score_prediction,
        _score_toc_sections,
        _select_documents,
    )
except ImportError:
    from research.regcom.scripts.run_task1_toc_pipeline import (
        LANGUAGES,
        _expand_candidate_pages,
        _fallback_candidate_pages,
        _group_records_by_doc,
        _heuristic_verify,
        _load_manifest_records,
        _load_page_texts,
        _macro_average,
        _normalize_text,
        _normalize_toc_entries,
        _openai_vision_verify,
        _render_page_image,
        _resolve_path,
        _resolve_verifier_runtime,
        _sanitize_cache_component,
        _similarity,
        _score_prediction,
        _score_toc_sections,
        _select_documents,
    )


LOCATOR_METHODS = (
    "lexicon",
    "lexicon_vlm_hybrid",
    "geometry",
    "heading_similarity",
    "vlm",
    "llm_text",
    "page_number_density",
    "cross_reference_validity",
)
EXTRACTOR_METHODS = (
    "regex_block",
    "regex_merge_bbox",
    "regex_concat",
    "vlm",
    "di_image_bbox",
    "di_text_bbox",
    "di_text",
)
HIERARCHY_METHODS = ("numeric_prefix", "indentation", "vlm")
SECTION_REASONERS = ("heuristic", "vlm")
DOCUMENT_LOADERS = ("auto", "fitz", "azure_di")

SECTION_REASONER_PROMPT_VERSION = "v2_specific_disclosure"
PAGE_RERANKERS = ("none", "text_overlap")
SECTION_LOCAL_EXPANSIONS = ("none", "vlm")
VERIFIER_MODES = ("single_page", "listwise_evidence")
RUN_PROFILES = ("default", "intended_v1")
NEIGHBOR_PAGE_SEED_COUNT = 2
LISTWISE_VERIFIER_PROMPT_VERSION = "v2_line_protocol"
LISTWISE_VERIFIER_MAX_PAGE_EXCERPT_CHARS = 500
SECTION_LOCAL_EXPANSION_PROMPT_VERSION = "v1_line_protocol"
SECTION_LOCAL_EXPANSION_MAX_PAGE_EXCERPT_CHARS = 350
SECTION_NEIGHBOR_OFFSETS = (1, 2, 3, -1)
SECTION_NEIGHBOR_MAX_ADDITIONS = 3
SECTION_NEIGHBOR_MAX_PAGE_GAP = 12
SECTION_SHORT_SPAN_THRESHOLD = 3
SASB_MAPPING_TITLE_CUES = ("mapping to sasb", "sasb index")
HEURISTIC_RESCUE_SECTION_LIMIT = 5
GENERIC_SECTION_CUES = (
    "about this report",
    "about the report",
    "about us",
    "approach",
    "awards",
    "ceo",
    "chair",
    "ethical business conduct",
    "esg highlights",
    "framework",
    "governance",
    "highlights",
    "letter from",
    "materiality",
    "overview",
    "policy",
    "policies",
    "recognition",
    "strategy",
    "summary",
    "sustainability strategy",
    "tcfd",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a VLM-guided RegCOM Task 1 pipeline.")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--language", choices=LANGUAGES, default="english")
    parser.add_argument(
        "--manifest-path",
        type=Path,
        help="Optional explicit subtask1 manifest path. Overrides --split/--language manifest resolution.",
    )
    parser.add_argument(
        "--run-profile",
        choices=RUN_PROFILES,
        default="default",
        help="Optional preset for proposal-style end-to-end runs.",
    )
    parser.add_argument(
        "--cid",
        action="append",
        default=[],
        help="Restrict to one or more document ids (repeatable, stem without .pdf).",
    )
    parser.add_argument(
        "--sid",
        action="append",
        default=[],
        help="Restrict to one or more metric ids within the selected documents (repeatable).",
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        default=1,
        help="Maximum number of documents to process when --cid is not provided.",
    )
    parser.add_argument(
        "--locator-method",
        choices=LOCATOR_METHODS,
        default="vlm",
        help="ToC page locator method for the proposal runner.",
    )
    parser.add_argument(
        "--extractor-method",
        choices=EXTRACTOR_METHODS,
        default="vlm",
        help="ToC entry extraction method for the proposal runner.",
    )
    parser.add_argument(
        "--hierarchy-method",
        choices=HIERARCHY_METHODS,
        default="numeric_prefix",
        help="ToC hierarchy builder method for the proposal runner.",
    )
    parser.add_argument(
        "--section-reasoner",
        choices=SECTION_REASONERS,
        default="vlm",
        help="How candidate ToC sections are selected for each metric.",
    )
    parser.add_argument("--max-sections", type=int, default=3, help="Top ToC sections to expand per metric.")
    parser.add_argument(
        "--max-pages-per-section",
        type=int,
        default=12,
        help="Maximum expanded pages per candidate ToC section.",
    )
    parser.add_argument(
        "--max-verified-pages",
        type=int,
        default=5,
        help="Maximum pages kept after verification per metric.",
    )
    parser.add_argument(
        "--max-toc-search-pages",
        type=int,
        default=20,
        help="Maximum number of early pages scanned for ToC localization.",
    )
    parser.add_argument(
        "--document-loader-method",
        choices=DOCUMENT_LOADERS,
        default="fitz",
        help="Page loader used by the ToC pipeline.",
    )
    parser.add_argument(
        "--verifier",
        choices=("heuristic", "openai_vision"),
        default="heuristic",
        help="Verification backend after ToC localization.",
    )
    parser.add_argument(
        "--verifier-mode",
        choices=VERIFIER_MODES,
        default="listwise_evidence",
        help="How openai_vision evaluates candidate pages in the proposal runner.",
    )
    parser.add_argument(
        "--page-reranker",
        choices=PAGE_RERANKERS,
        default="text_overlap",
        help="Rerank pages inside selected ToC sections before verification.",
    )
    parser.add_argument(
        "--section-local-expansion",
        choices=SECTION_LOCAL_EXPANSIONS,
        default="none",
        help="Optionally use VLM to refine local pages within the selected sections before verification.",
    )
    parser.add_argument(
        "--section-local-max-sections",
        type=int,
        default=2,
        help="Maximum number of selected sections inspected by the section-local expansion stage.",
    )
    parser.add_argument(
        "--section-local-max-scope-pages",
        type=int,
        default=12,
        help="Maximum number of local pages jointly inspected by the section-local expansion stage.",
    )
    parser.add_argument(
        "--section-local-max-selected-pages",
        type=int,
        default=4,
        help="Maximum pages promoted by the section-local expansion stage before verifier reranking.",
    )
    parser.add_argument(
        "--verifier-compare-top-k",
        type=int,
        default=20,
        help="Maximum top-ranked candidate pages compared jointly by the listwise verifier.",
    )
    parser.add_argument(
        "--neighbor-page-range",
        type=int,
        default=3,
        help="Expand candidate pages around the highest reranked pages within a +/- window.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", ""),
        help="Optional VLM model override; defaults to the resolved deployment.",
    )
    parser.add_argument("--page-dpi", type=int, default=150, help="Render DPI for page images when using openai_vision.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.regcom_task1_runs_dir,
        help="Directory under which run artifacts will be written.",
    )
    return parser.parse_args()


def _apply_run_profile(args: argparse.Namespace) -> argparse.Namespace:
    profile_overrides: dict[str, Any] = {}
    if args.run_profile == "intended_v1":
        profile_overrides = {
            "locator_method": "lexicon_vlm_hybrid",
            "section_reasoner": "vlm",
            "max_sections": 1,
            "verifier": "openai_vision",
            "verifier_mode": "listwise_evidence",
            "page_reranker": "text_overlap",
            "max_toc_search_pages": 20,
        }
        for field_name, value in profile_overrides.items():
            setattr(args, field_name, value)
    setattr(args, "profile_overrides", profile_overrides)
    return args


def _uses_vlm(args: argparse.Namespace) -> bool:
    return (
        args.locator_method in {"vlm", "lexicon_vlm_hybrid"}
        or args.extractor_method in {"vlm", "di_image_bbox", "di_text_bbox", "di_text"}
        or args.hierarchy_method == "vlm"
        or args.section_reasoner == "vlm"
        or args.section_local_expansion == "vlm"
        or args.verifier == "openai_vision"
    )


def _empty_vlm_runtime(requested_model: str | None) -> dict[str, Any]:
    requested_model_text = (requested_model or "").strip()
    return {
        "requested_model": requested_model_text,
        "effective_model": requested_model_text,
        "provider": "local",
        "endpoint": "",
        "api_key": "",
        "deployment": "",
        "endpoint_source": "",
        "api_key_source": "",
        "deployment_source": "",
        "endpoint_required": False,
        "propagated": False,
        "vlm_ready": False,
    }


def _section_reasoner_method(reasoner: str) -> str:
    if reasoner == "vlm":
        return "vlm_toc_section_reasoning"
    return "heuristic_toc_title_match"


def _section_local_expansion_method(expansion: str) -> str:
    if expansion == "vlm":
        return f"vlm_section_local_expansion_{SECTION_LOCAL_EXPANSION_PROMPT_VERSION}"
    return "none"


def _proposal_verifier_method_label(args: argparse.Namespace, verifier_runtime: dict[str, Any]) -> str:
    if args.verifier != "openai_vision":
        return "heuristic"
    base_method = str(verifier_runtime["method_label"])
    if args.verifier_mode == "single_page":
        return base_method
    return f"{base_method}__{args.verifier_mode}_{LISTWISE_VERIFIER_PROMPT_VERSION}"


def _proposal_method_label(args: argparse.Namespace, verifier_runtime: dict[str, Any]) -> str:
    if args.run_profile == "intended_v1":
        return "paper_intended_v1"
    verifier_method = (
        _proposal_verifier_method_label(args, verifier_runtime)
        if args.verifier == "openai_vision"
        else "heuristic_verifier"
    )
    if (
        args.locator_method == "vlm"
        and args.extractor_method == "vlm"
        and args.hierarchy_method == "numeric_prefix"
        and args.section_reasoner == "vlm"
        and args.section_local_expansion == "none"
        and args.verifier == "heuristic"
    ):
        return "vlm_toc_grounding__vlm_section_reasoning__heuristic_verifier"
    parts = [
        args.locator_method,
        args.extractor_method,
        args.hierarchy_method,
        _section_reasoner_method(args.section_reasoner),
    ]
    if args.section_local_expansion != "none":
        parts.append(_section_local_expansion_method(args.section_local_expansion))
    parts.append(verifier_method)
    return "__".join(parts)


def _build_toc_pipeline(
    *,
    locator_method: str,
    args: argparse.Namespace,
    vlm_runtime: dict[str, Any],
) -> ToCPipeline:
    return ToCPipeline(
        locator_method=locator_method,
        extractor_method=args.extractor_method,
        hierarchy_method=args.hierarchy_method,
        azure_openai_endpoint=str(vlm_runtime.get("endpoint") or ""),
        azure_openai_key=str(vlm_runtime.get("api_key") or ""),
        azure_openai_deployment=str(vlm_runtime.get("effective_model") or vlm_runtime.get("deployment") or ""),
        max_toc_search_pages=args.max_toc_search_pages,
        document_loader_method=args.document_loader_method,
    )


def _toc_page_span_from_pipeline(pipeline: ToCPipeline) -> list[int]:
    first_page = pipeline.last_toc_first_page
    last_page = pipeline.last_toc_last_page
    if not isinstance(first_page, int) or not isinstance(last_page, int):
        return []
    return list(range(first_page + 1, last_page + 2))


def _toc_page_span(toc_pages: list[Any]) -> list[int]:
    page_numbers: list[int] = []
    for toc_page in toc_pages:
        page_idx = getattr(toc_page, "page_idx", None)
        if isinstance(page_idx, int):
            page_numbers.append(page_idx + 1)
    return page_numbers


def _extract_toc_entries_from_pages(
    *,
    pipeline: ToCPipeline,
    pdf_path: Path,
    all_pages: list[Any],
    toc_pages: list[Any],
    total_pages: int,
) -> list[dict[str, Any]]:
    if not toc_pages:
        pipeline.last_toc_first_page = None
        pipeline.last_toc_last_page = None
        return []

    pipeline.last_toc_first_page = getattr(toc_pages[0], "page_idx", None)
    pipeline.last_toc_last_page = getattr(toc_pages[-1], "page_idx", None)
    toc_last = getattr(toc_pages[-1], "page_idx", None)
    if not isinstance(toc_last, int):
        return []

    entries = pipeline._extract(toc_pages)
    if not entries:
        return []

    offset = pipeline._resolve_offset_from_pdf(str(pdf_path), entries, toc_last)
    max_page = max(len(all_pages) - 1, 0)
    for entry in entries:
        if entry.page_number is not None:
            entry.pdf_page_start = min(max_page, max(0, entry.page_number - 1 + offset))

    for index, entry in enumerate(entries):
        if entry.pdf_page_start is None:
            continue
        next_start = next(
            (candidate.pdf_page_start for candidate in entries[index + 1:] if candidate.pdf_page_start is not None),
            None,
        )
        entry.pdf_page_end = (
            max(entry.pdf_page_start, next_start - 1)
            if next_start is not None
            else max_page
        )

    return _normalize_toc_entries(entries, total_pages=total_pages)


def _select_toc_entries(
    *,
    pdf_path: Path,
    total_pages: int,
    args: argparse.Namespace,
    vlm_runtime: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if args.locator_method != "lexicon_vlm_hybrid":
        pipeline = _build_toc_pipeline(locator_method=args.locator_method, args=args, vlm_runtime=vlm_runtime)
        entries = _normalize_toc_entries(pipeline.run(str(pdf_path)), total_pages=total_pages)
        return entries, {
            "strategy": args.locator_method,
            "selected_source": args.locator_method,
            "toc_pages": _toc_page_span_from_pipeline(pipeline),
            "selected_entry_count": len(entries),
        }

    hybrid_pipeline = _build_toc_pipeline(locator_method="vlm", args=args, vlm_runtime=vlm_runtime)
    all_pages = hybrid_pipeline._load_pages(str(pdf_path))
    search_pages = all_pages[: args.max_toc_search_pages]

    hybrid_pipeline.locator_method = "lexicon"
    lexicon_toc_pages = hybrid_pipeline._locate(search_pages, all_pages)
    lexicon_pages = _toc_page_span(lexicon_toc_pages)

    hybrid_pipeline.locator_method = "vlm"
    vlm_toc_pages = hybrid_pipeline._locate(search_pages, all_pages)
    vlm_pages = _toc_page_span(vlm_toc_pages)

    lexicon_page_set = set(lexicon_pages)
    vlm_page_set = set(vlm_pages)
    agreement = bool(lexicon_page_set and vlm_page_set and lexicon_page_set & vlm_page_set)
    details = {
        "strategy": "lexicon_vlm_hybrid",
        "lexicon_pages": lexicon_pages,
        "lexicon_entry_count": None,
        "vlm_pages": vlm_pages,
        "vlm_entry_count": None,
        "vlm_agrees_with_lexicon": agreement,
    }

    selected_toc_pages: list[Any] = []
    if lexicon_toc_pages and agreement:
        details["selected_source"] = "lexicon_verified_by_vlm"
        details["toc_pages"] = lexicon_pages
        selected_toc_pages = lexicon_toc_pages
    elif vlm_toc_pages:
        details["selected_source"] = "vlm_fallback"
        details["toc_pages"] = vlm_pages
        selected_toc_pages = vlm_toc_pages
    elif lexicon_toc_pages:
        details["selected_source"] = "lexicon_rescue_after_vlm_empty"
        details["toc_pages"] = lexicon_pages
        selected_toc_pages = lexicon_toc_pages
    else:
        details["selected_source"] = "no_toc_found"
        details["toc_pages"] = []
        details["selected_entry_count"] = 0
        return [], details

    entries = _extract_toc_entries_from_pages(
        pipeline=hybrid_pipeline,
        pdf_path=pdf_path,
        all_pages=all_pages,
        toc_pages=selected_toc_pages,
        total_pages=total_pages,
    )
    if details["selected_source"] in {"lexicon_verified_by_vlm", "lexicon_rescue_after_vlm_empty"}:
        details["lexicon_entry_count"] = len(entries)
    if details["selected_source"] == "vlm_fallback":
        details["vlm_entry_count"] = len(entries)
    details["selected_entry_count"] = len(entries)
    return entries, details


def _vlm_section_reasoner_cache_file(
    *,
    cid: str,
    sid: str,
    provider: str,
    model: str,
) -> Path:
    return (
        settings.regcom_task1_vlm_cache_dir
        / "section_reasoner"
        / SECTION_REASONER_PROMPT_VERSION
        / _sanitize_cache_component(provider)
        / _sanitize_cache_component(model)
        / f"{_sanitize_cache_component(cid)}__{_sanitize_cache_component(sid)}.json"
    )


def _is_generic_section_title(title: str | None) -> bool:
    normalized = _normalize_text(title)
    if not normalized:
        return True
    return any(cue in normalized for cue in GENERIC_SECTION_CUES)


def _section_query(topic: str | None, metric: str | None) -> str:
    return " ".join(part for part in (topic, metric) if part)


def _build_prompt_entries(
    *,
    topic: str | None,
    metric: str | None,
    toc_entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    query = _section_query(topic, metric)
    prompt_entries: list[dict[str, Any]] = []
    for entry in toc_entries[:80]:
        title = entry.get("title") or ""
        section_number = entry.get("section_number") or ""
        score = _similarity(query, " ".join(part for part in (section_number, title) if part))
        start = entry.get("pdf_page_start")
        end = entry.get("pdf_page_end")
        page_span = 0
        if isinstance(start, int) and isinstance(end, int):
            page_span = max(0, end - start + 1)
        prompt_entries.append(
            {
                "rank": entry["rank"],
                "section_number": section_number,
                "title": title,
                "level": entry.get("level"),
                "page_start": start,
                "page_end": end,
                "page_span": page_span,
                "title_match_hint": round(score, 6),
                "generic_section_flag": _is_generic_section_title(title),
            }
        )
    return prompt_entries


def _truncate_prompt_text(text: str | None, max_chars: int) -> str:
    normalized = _normalize_text(text)
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max(0, max_chars - 3)].rstrip() + "..."


def _listwise_verifier_cache_file(
    *,
    cid: str,
    sid: str,
    provider: str,
    model: str,
    page_dpi: int,
    compare_pages: list[int],
    compare_top_k: int,
    max_verified_pages: int,
) -> Path:
    page_key = "-".join(f"{page_number:04d}" for page_number in compare_pages) or "none"
    return (
        settings.regcom_task1_vlm_cache_dir
        / "verifier_listwise"
        / LISTWISE_VERIFIER_PROMPT_VERSION
        / _sanitize_cache_component(provider)
        / _sanitize_cache_component(model)
        / f"dpi{page_dpi}"
        / f"topk{max(1, compare_top_k)}_keep{max(1, max_verified_pages)}"
        / f"{_sanitize_cache_component(cid)}__{_sanitize_cache_component(sid)}__{page_key}.json"
    )


def _section_local_expansion_cache_file(
    *,
    cid: str,
    sid: str,
    provider: str,
    model: str,
    page_dpi: int,
    scope_pages: list[int],
    inspected_section_ranks: list[int],
    max_selected_pages: int,
) -> Path:
    page_key = "-".join(f"{page_number:04d}" for page_number in scope_pages) or "none"
    section_key = "-".join(str(rank) for rank in inspected_section_ranks) or "none"
    return (
        settings.regcom_task1_vlm_cache_dir
        / "section_local_expansion"
        / SECTION_LOCAL_EXPANSION_PROMPT_VERSION
        / _sanitize_cache_component(provider)
        / _sanitize_cache_component(model)
        / f"dpi{page_dpi}"
        / f"keep{max(1, max_selected_pages)}"
        / f"{_sanitize_cache_component(cid)}__{_sanitize_cache_component(sid)}__s{section_key}__{page_key}.json"
    )


def _build_section_local_scope_pages(
    *,
    topic: str | None,
    metric: str | None,
    candidate_sections: list[dict[str, Any]],
    candidate_pages: list[int],
    candidate_page_details: list[dict[str, Any]],
    page_texts: list[str],
    max_sections: int,
    max_scope_pages: int,
) -> tuple[list[int], list[dict[str, Any]], list[int]]:
    if max_scope_pages <= 0:
        return [], [], []

    inspected_sections = candidate_sections[: max(1, max_sections)]
    inspected_ranks = [
        int(section["rank"])
        for section in inspected_sections
        if isinstance(section.get("rank"), int)
    ]
    detail_by_page = {
        int(detail["page"]): dict(detail)
        for detail in candidate_page_details
        if isinstance(detail, dict) and isinstance(detail.get("page"), int)
    }

    scoped_pages: list[int] = []
    seen_pages: set[int] = set()
    for page_number in candidate_pages:
        if page_number in seen_pages:
            continue
        for section in inspected_sections:
            start = section.get("pdf_page_start")
            end = section.get("pdf_page_end")
            if isinstance(start, int) and isinstance(end, int) and start <= page_number <= end:
                scoped_pages.append(page_number)
                seen_pages.add(page_number)
                break
        if len(scoped_pages) >= max_scope_pages:
            break

    query = _section_query(topic, metric)
    section_candidates: list[tuple[float, int, dict[str, Any]]] = []
    for section in inspected_sections:
        start = section.get("pdf_page_start")
        end = section.get("pdf_page_end")
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        section_pages = [page for page in candidate_pages if start <= page <= end]
        for page_number in range(max(1, start), min(len(page_texts), end) + 1):
            if page_number in seen_pages:
                continue
            page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
            metric_score = _similarity(query, page_text[:6000])
            distance = (
                min(abs(page_number - seed_page) for seed_page in section_pages)
                if section_pages
                else 0
            )
            proximity_bonus = 1.0 / (distance + 1.0)
            combined = (0.8 * metric_score) + (0.2 * proximity_bonus)
            section_candidates.append(
                (
                    combined,
                    page_number,
                    {
                        "page": page_number,
                        "score": round(combined, 6),
                        "metric_score": round(metric_score, 6),
                        "distance_from_local_seed": distance,
                        "section_rank": section.get("rank"),
                        "section_title": section.get("title"),
                        "candidate_source": "section_local_scope",
                    },
                )
            )

    section_candidates.sort(key=lambda item: (-item[0], item[1]))
    for _, page_number, detail in section_candidates:
        if len(scoped_pages) >= max_scope_pages:
            break
        if page_number in seen_pages:
            continue
        scoped_pages.append(page_number)
        seen_pages.add(page_number)
        detail_by_page.setdefault(page_number, detail)

    scoped_details = [
        detail_by_page.get(page_number)
        or {
            "page": page_number,
            "score": 0.0,
            "candidate_source": "section_local_scope",
        }
        for page_number in scoped_pages
    ]
    return scoped_pages, scoped_details, inspected_ranks


def _expand_candidate_pages_by_vlm_section_local(
    *,
    vlm_client: Any,
    provider: str,
    model: str,
    pdf_path: Path,
    cid: str,
    sid: str,
    topic: str | None,
    metric: str | None,
    candidate_sections: list[dict[str, Any]],
    candidate_pages: list[int],
    candidate_page_details: list[dict[str, Any]],
    page_texts: list[str],
    page_dpi: int,
    max_sections: int,
    max_scope_pages: int,
    max_selected_pages: int,
) -> tuple[list[int], list[dict[str, Any]], dict[str, Any]]:
    details: dict[str, Any] = {
        "enabled": True,
        "method": "vlm",
        "prompt_version": SECTION_LOCAL_EXPANSION_PROMPT_VERSION,
        "section_is_correct": None,
        "search_scope": {},
        "estimated_offset_from_seed": None,
        "selected_pages": [],
        "added_pages": [],
        "overall_reason": "",
        "page_assessments": [],
    }
    if not candidate_pages:
        details["reason"] = "no_candidate_pages"
        return candidate_pages, candidate_page_details, details
    if not candidate_sections:
        details["reason"] = "no_candidate_sections"
        return candidate_pages, candidate_page_details, details

    scope_pages, scope_page_details, inspected_ranks = _build_section_local_scope_pages(
        topic=topic,
        metric=metric,
        candidate_sections=candidate_sections,
        candidate_pages=candidate_pages,
        candidate_page_details=candidate_page_details,
        page_texts=page_texts,
        max_sections=max_sections,
        max_scope_pages=max_scope_pages,
    )
    if not scope_pages:
        details["reason"] = "empty_search_scope"
        return candidate_pages, candidate_page_details, details

    scope_page_set = set(scope_pages)

    def _coerce_float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _coerce_int(value: Any) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _parse_response(raw_content: str) -> dict[str, Any]:
        page_assessments_local: list[dict[str, Any]] = []
        section_is_correct_local: str | None = None
        estimated_offset_local: int | None = None
        selected_pages_local: list[int] = []
        search_scope_local: dict[str, Any] = {
            "scope_type": "section_local",
            "section_ranks": inspected_ranks,
            "included_pages": scope_pages,
        }
        overall_reason_local = ""
        page_line_pattern = re.compile(
            r"^PAGE\s+(?P<page>\d+)\s*\|\s*role=(?P<role>[a-z_]+)"
            r"\s*\|\s*add=(?P<add>yes|no|true|false)"
            r"\s*\|\s*score=(?P<score>[0-9]*\.?[0-9]+)"
            r"\s*\|\s*reason=(?P<reason>.*)$",
            flags=re.IGNORECASE,
        )
        for raw_line in raw_content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.upper().startswith("SECTION_CORRECT:"):
                value = line.split(":", 1)[1].strip().lower()
                if value in {"yes", "no"}:
                    section_is_correct_local = value
                continue
            if line.upper().startswith("SEARCH_SCOPE:"):
                payload = line.split(":", 1)[1].strip()
                scope_reason = ""
                pages_from_model: list[int] = []
                section_ranks_local = list(inspected_ranks)
                for segment in payload.split("|"):
                    key, _, value = segment.strip().partition("=")
                    key = key.strip().lower()
                    value = value.strip()
                    if key == "pages":
                        pages_from_model = [
                            int(page)
                            for page in re.findall(r"\d+", value)
                            if int(page) in scope_page_set
                        ]
                    elif key == "section_ranks":
                        parsed_ranks = [int(rank) for rank in re.findall(r"\d+", value)]
                        if parsed_ranks:
                            section_ranks_local = parsed_ranks
                    elif key == "reason":
                        scope_reason = value
                search_scope_local = {
                    "scope_type": "section_local",
                    "section_ranks": section_ranks_local,
                    "included_pages": pages_from_model or scope_pages,
                    "reason": scope_reason,
                }
                continue
            if line.upper().startswith("ESTIMATED_OFFSET_FROM_SEED:"):
                estimated_offset_local = _coerce_int(line.split(":", 1)[1].strip())
                continue
            if line.upper().startswith("SELECTED:"):
                selected_text = line.split(":", 1)[1].strip()
                if selected_text.lower() not in {"", "none"}:
                    for page_number in re.findall(r"\d+", selected_text):
                        parsed_page = int(page_number)
                        if parsed_page in scope_page_set and parsed_page not in selected_pages_local:
                            selected_pages_local.append(parsed_page)
                continue
            if line.upper().startswith("OVERALL:"):
                overall_reason_local = line.split(":", 1)[1].strip()
                continue
            match = page_line_pattern.match(line)
            if not match:
                continue
            page_number = int(match.group("page"))
            if page_number not in scope_page_set:
                continue
            page_assessments_local.append(
                {
                    "page": page_number,
                    "role": match.group("role").strip().lower(),
                    "add": match.group("add").strip().lower() in {"yes", "true"},
                    "score": max(0.0, min(1.0, _coerce_float(match.group("score")))),
                    "reason": match.group("reason").strip(),
                }
            )

        if not page_assessments_local:
            raise ValueError(f"section-local expansion returned no parsable PAGE lines: {raw_content[:280]}")
        return {
            "section_is_correct": section_is_correct_local,
            "search_scope": search_scope_local,
            "estimated_offset_from_seed": estimated_offset_local,
            "selected_pages": selected_pages_local,
            "page_assessments": page_assessments_local,
            "overall_reason": overall_reason_local,
            "raw_response": raw_content,
        }

    cache_file = _section_local_expansion_cache_file(
        cid=cid,
        sid=sid,
        provider=provider,
        model=model,
        page_dpi=page_dpi,
        scope_pages=scope_pages,
        inspected_section_ranks=inspected_ranks,
        max_selected_pages=max_selected_pages,
    )

    try:
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            section_context = [
                " ".join(part for part in (section.get("section_number"), section.get("title")) if part).strip()
                for section in candidate_sections[: max(1, max_sections)]
            ]
            seed_pages = scope_pages[: min(len(scope_pages), max_selected_pages)]
            content: list[dict[str, Any]] = []
            scope_lines: list[str] = []
            for page_number in scope_pages:
                page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
                page_detail = next(
                    (detail for detail in scope_page_details if detail.get("page") == page_number),
                    {},
                )
                scope_lines.append(
                    " | ".join(
                        [
                            f"page={page_number}",
                            f"section={page_detail.get('section_title') or 'n/a'}",
                            f"source={page_detail.get('candidate_source') or 'candidate'}",
                            f"score={page_detail.get('score', 0.0)}",
                            f"excerpt={_truncate_prompt_text(page_text, SECTION_LOCAL_EXPANSION_MAX_PAGE_EXCERPT_CHARS)}",
                        ]
                    )
                )
                _, image_base64 = _render_page_image(pdf_path, page_number, page_dpi)
                content.extend(
                    [
                        {"type": "text", "text": f"Scope page {page_number} image"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    ]
                )

            prompt = (
                "You are refining a local page search inside already selected ESG report sections. "
                "Decide whether the selected section scope looks correct for the metric, then identify which pages inside the local scope belong to the same disclosure unit. "
                "Prefer pages with the actual evidence, numeric values, tables, charts, year labels, totals, rates, target progress, or direct disclosure narrative. "
                "Down-rank heading pages, locator/index pages, glossy framing pages, and section openers that introduce a topic without the actual disclosure.\n\n"
                "Return EXACTLY this plain-text format, with no JSON and no markdown:\n"
                "SECTION_CORRECT: <yes/no>\n"
                "SEARCH_SCOPE: section_ranks=<comma-separated ranks or none> | pages=<comma-separated page numbers from the inspected scope or none> | reason=<short phrase>\n"
                "ESTIMATED_OFFSET_FROM_SEED: <integer or unknown>\n"
                f"SELECTED: <comma-separated page numbers from the inspected scope, max {max_selected_pages}, or none>\n"
                "OVERALL: <short reason without quotes>\n"
                "PAGE <page> | role=<primary/supporting/continuation/heading/framing/irrelevant> | add=<yes/no> | score=<0.00-1.00> | reason=<short phrase>\n"
                "Write one PAGE line for every inspected scope page.\n\n"
                f"Topic: {topic or ''}\n"
                f"Metric: {metric or ''}\n"
                f"Candidate sections: {'; '.join(part for part in section_context if part) or 'n/a'}\n"
                f"Current candidate pages (best-first): {candidate_pages}\n"
                f"Seed pages (best-first local scope): {seed_pages}\n"
                f"Inspected scope pages: {scope_pages}\n\n"
                + "\n\n".join(scope_lines)
            )
            response = vlm_client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}, *content],
                    }
                ],
                temperature=0,
                max_completion_tokens=800,
            )
            raw_content = response.choices[0].message.content or ""
            payload = _parse_response(raw_content)
            payload["scope_pages"] = scope_pages
            payload["seed_pages"] = seed_pages
            payload["model"] = model
            payload["provider"] = provider
            payload["prompt_version"] = SECTION_LOCAL_EXPANSION_PROMPT_VERSION
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        assessment_by_page: dict[int, dict[str, Any]] = {}
        raw_assessments = payload.get("page_assessments") if isinstance(payload, dict) else []
        if isinstance(raw_assessments, list):
            for raw_assessment in raw_assessments:
                if not isinstance(raw_assessment, dict):
                    continue
                page_number = raw_assessment.get("page")
                if not isinstance(page_number, int) or page_number not in scope_page_set:
                    continue
                assessment_by_page[page_number] = {
                    "page": page_number,
                    "role": str(raw_assessment.get("role") or "irrelevant"),
                    "add": bool(raw_assessment.get("add")),
                    "score": max(0.0, min(1.0, _coerce_float(raw_assessment.get("score")))),
                    "reason": str(raw_assessment.get("reason") or ""),
                }

        selected_pages: list[int] = []
        raw_selected_pages = payload.get("selected_pages") if isinstance(payload, dict) else []
        if isinstance(raw_selected_pages, list):
            for raw_page in raw_selected_pages:
                if isinstance(raw_page, int) and raw_page in scope_page_set and raw_page not in selected_pages:
                    selected_pages.append(raw_page)
        if not selected_pages and assessment_by_page:
            ranked_assessments = sorted(
                assessment_by_page.values(),
                key=lambda item: (-item["score"], item["page"]),
            )
            selected_pages = [
                item["page"]
                for item in ranked_assessments
                if item["role"] in {"primary", "supporting", "continuation"} and item["add"]
            ][:max_selected_pages]
        else:
            selected_pages = selected_pages[:max_selected_pages]

        detail_by_page = {
            int(detail["page"]): dict(detail)
            for detail in candidate_page_details
            if isinstance(detail, dict) and isinstance(detail.get("page"), int)
        }
        for page_number in scope_pages:
            assessment = assessment_by_page.get(page_number, {})
            detail = detail_by_page.get(page_number, {"page": page_number})
            detail["section_local_role"] = assessment.get("role")
            detail["section_local_score"] = round(_coerce_float(assessment.get("score")), 6)
            detail["section_local_reason"] = assessment.get("reason")
            detail["section_local_selected"] = page_number in selected_pages
            if page_number in selected_pages:
                detail.setdefault("candidate_source", "vlm_section_local")
            detail_by_page[page_number] = detail

        reordered_pages = list(selected_pages)
        for page_number in candidate_pages:
            if page_number not in reordered_pages:
                reordered_pages.append(page_number)

        reordered_details = [detail_by_page.get(page_number, {"page": page_number}) for page_number in reordered_pages]
        details.update(
            {
                "section_is_correct": payload.get("section_is_correct") if isinstance(payload, dict) else None,
                "search_scope": payload.get("search_scope") if isinstance(payload, dict) else {},
                "estimated_offset_from_seed": payload.get("estimated_offset_from_seed") if isinstance(payload, dict) else None,
                "selected_pages": selected_pages,
                "added_pages": [page for page in selected_pages if page not in candidate_pages],
                "overall_reason": payload.get("overall_reason") if isinstance(payload, dict) else "",
                "page_assessments": list(assessment_by_page.values()),
                "scope_pages": scope_pages,
                "inspected_section_ranks": inspected_ranks,
            }
        )
        return reordered_pages, reordered_details, details
    except Exception as exc:
        details["reason"] = f"section_local_expansion_failed: {exc}"
        return candidate_pages, candidate_page_details, details


def _openai_vision_verify_listwise(
    *,
    pdf_path: Path,
    cid: str,
    sid: str,
    topic: str | None,
    metric: str | None,
    candidate_pages: list[int],
    candidate_sections: list[dict[str, Any]],
    candidate_page_details: list[dict[str, Any]],
    page_texts: list[str],
    verifier_runtime: dict[str, Any],
    model: str,
    page_dpi: int,
    max_verified_pages: int,
    compare_top_k: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required for --verifier openai_vision") from exc

    if not candidate_pages:
        return [], []

    compare_limit = max(1, min(compare_top_k, len(candidate_pages)))
    compare_pages = candidate_pages[:compare_limit]
    compared_page_set = set(compare_pages)
    detail_by_page = {
        int(detail["page"]): detail
        for detail in candidate_page_details
        if isinstance(detail, dict) and isinstance(detail.get("page"), int)
    }

    def _coerce_float(value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _coerce_bool(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return bool(value)

    def _clamp_score(value: Any) -> float:
        return max(0.0, min(1.0, _coerce_float(value)))

    def _parse_listwise_response(raw_content: str) -> dict[str, Any]:
        selected_pages_local: list[int] = []
        overall_reason = ""
        page_assessments_local: list[dict[str, Any]] = []
        page_line_pattern = re.compile(
            r"^PAGE\s+(?P<page>\d+)\s*\|\s*evidence=(?P<evidence>[0-9]*\.?[0-9]+)"
            r"\s*\|\s*framing=(?P<framing>[0-9]*\.?[0-9]+)"
            r"\s*\|\s*evidence_bearing=(?P<bearing>yes|no|true|false)"
            r"\s*\|\s*signals=(?P<signals>.*?)\s*\|\s*reason=(?P<reason>.*)$",
            flags=re.IGNORECASE,
        )

        for raw_line in raw_content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.upper().startswith("SELECTED:"):
                selected_text = line.split(":", 1)[1].strip()
                if selected_text.lower() not in {"", "none"}:
                    for page_number in re.findall(r"\d+", selected_text):
                        parsed_page = int(page_number)
                        if parsed_page in compared_page_set and parsed_page not in selected_pages_local:
                            selected_pages_local.append(parsed_page)
                continue
            if line.upper().startswith("OVERALL:"):
                overall_reason = line.split(":", 1)[1].strip()
                continue
            match = page_line_pattern.match(line)
            if not match:
                continue
            page_number = int(match.group("page"))
            if page_number not in compared_page_set:
                continue
            page_assessments_local.append(
                {
                    "page": page_number,
                    "evidence_score": _clamp_score(match.group("evidence")),
                    "framing_penalty": _clamp_score(match.group("framing")),
                    "is_evidence_bearing": _coerce_bool(match.group("bearing")),
                    "evidence_signals": match.group("signals").strip(),
                    "reason": match.group("reason").strip(),
                }
            )

        if not page_assessments_local:
            raise ValueError(f"listwise verifier returned no parsable PAGE lines: {raw_content[:280]}")
        return {
            "selected_pages": selected_pages_local,
            "page_assessments": page_assessments_local,
            "overall_reason": overall_reason,
            "raw_response": raw_content,
        }

    cache_file = _listwise_verifier_cache_file(
        cid=cid,
        sid=sid,
        provider=str(verifier_runtime.get("provider") or "openai"),
        model=model,
        page_dpi=page_dpi,
        compare_pages=compare_pages,
        compare_top_k=compare_top_k,
        max_verified_pages=max_verified_pages,
    )

    try:
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            client_kwargs: dict[str, Any] = {"api_key": verifier_runtime["api_key"]}
            if verifier_runtime.get("endpoint"):
                client_kwargs["base_url"] = verifier_runtime["endpoint"]
            client = OpenAI(**client_kwargs)

            candidate_lines: list[str] = []
            content: list[dict[str, Any]] = []
            section_context = [
                " ".join(
                    part for part in (section.get("section_number"), section.get("title")) if part
                ).strip()
                for section in candidate_sections
            ]
            for rank, page_number in enumerate(compare_pages, start=1):
                detail = detail_by_page.get(page_number, {})
                page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
                candidate_lines.append(
                    " | ".join(
                        [
                            f"Candidate {rank}",
                            f"page={page_number}",
                            f"section={detail.get('section_title') or 'n/a'}",
                            f"source={detail.get('candidate_source') or 'toc_section'}",
                            f"distance={detail.get('distance_from_seed', 'n/a')}",
                            f"rerank={detail.get('score', 0.0)}",
                            f"metric_overlap={detail.get('metric_score', 0.0)}",
                            f"section_overlap={detail.get('section_score', 0.0)}",
                            f"excerpt={_truncate_prompt_text(page_text, LISTWISE_VERIFIER_MAX_PAGE_EXCERPT_CHARS)}",
                        ]
                    )
                )
                _, image_base64 = _render_page_image(pdf_path, page_number, page_dpi)
                content.extend(
                    [
                        {"type": "text", "text": f"Candidate page {page_number} image"},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                    ]
                )

            prompt = (
                "You are selecting the best evidence-bearing disclosure pages for a SASB metric from an ESG report. "
                "Compare all candidate pages jointly before deciding. Prefer the page that contains the actual disclosure evidence, "
                "not the page that merely introduces a section.\n\n"
                "Evidence-bearing pages usually contain concrete disclosure signals such as numeric values, year labels, totals, rates, "
                "tables, charts, incident counts, target progress, or direct narrative reporting the metric outcome.\n"
                "Down-rank pages that are mainly headings, chapter dividers, glossy framing pages, policy/strategy summaries, governance overviews, "
                "letters, or pages that only announce a section without the actual disclosure details.\n\n"
                "Return EXACTLY this plain-text format, with no JSON, no markdown, no bullets, and no extra commentary:\n"
                f"SELECTED: <comma-separated page numbers from the candidate set, max {max_verified_pages}, or none>\n"
                "OVERALL: <short reason without quotes>\n"
                "PAGE <page> | evidence=<0.00-1.00> | framing=<0.00-1.00> | evidence_bearing=<yes/no> | signals=<short phrase without pipes> | reason=<short phrase without pipes>\n"
                "Write one PAGE line for every candidate page.\n\n"
                "Example:\n"
                "SELECTED: 19\n"
                "OVERALL: page 19 contains the emissions table\n"
                "PAGE 16 | evidence=0.22 | framing=0.78 | evidence_bearing=no | signals=section opener | reason=heading page\n"
                "PAGE 19 | evidence=0.94 | framing=0.05 | evidence_bearing=yes | signals=table numeric values | reason=contains actual disclosure\n\n"
                f"Topic: {topic or ''}\n"
                f"Metric: {metric or ''}\n"
                f"Candidate sections: {'; '.join(part for part in section_context if part) or 'n/a'}\n"
                f"Candidate pages (best-first): {compare_pages}\n\n"
                + "\n\n".join(candidate_lines)
            )
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": prompt}, *content],
                    }
                ],
                temperature=0,
                max_completion_tokens=600,
            )
            raw_content = response.choices[0].message.content or ""
            payload = _parse_listwise_response(raw_content)
            payload["compared_pages"] = compare_pages
            payload["model"] = model
            payload["verifier_provider"] = verifier_runtime.get("provider")
            payload["verifier_deployment"] = verifier_runtime.get("deployment")
            payload["verifier_mode"] = "listwise_evidence"
            payload["prompt_version"] = LISTWISE_VERIFIER_PROMPT_VERSION
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        assessment_by_page: dict[int, dict[str, Any]] = {}
        raw_assessments = payload.get("page_assessments") if isinstance(payload, dict) else []
        if isinstance(raw_assessments, list):
            for raw_assessment in raw_assessments:
                if not isinstance(raw_assessment, dict):
                    continue
                page_number = raw_assessment.get("page")
                if not isinstance(page_number, int) or page_number not in compared_page_set:
                    continue
                evidence_score = _clamp_score(raw_assessment.get("evidence_score"))
                framing_penalty = _clamp_score(raw_assessment.get("framing_penalty"))
                assessment_by_page[page_number] = {
                    "page": page_number,
                    "evidence_score": evidence_score,
                    "framing_penalty": framing_penalty,
                    "score": round(max(0.0, min(1.0, evidence_score - (0.35 * framing_penalty))), 6),
                    "is_evidence_bearing": _coerce_bool(raw_assessment.get("is_evidence_bearing")),
                    "evidence_signals": raw_assessment.get("evidence_signals") or "",
                    "reason": raw_assessment.get("reason") or "",
                }

        selected_pages: list[int] = []
        raw_selected_pages = payload.get("selected_pages") if isinstance(payload, dict) else []
        if isinstance(raw_selected_pages, list):
            for raw_page in raw_selected_pages:
                if isinstance(raw_page, int) and raw_page in compared_page_set and raw_page not in selected_pages:
                    selected_pages.append(raw_page)
        if not selected_pages and assessment_by_page:
            ranked_assessments = sorted(
                assessment_by_page.values(),
                key=lambda item: (-item["score"], item["page"]),
            )
            threshold = max(0.25, ranked_assessments[0]["score"] * 0.7)
            selected_pages = [
                item["page"]
                for item in ranked_assessments
                if item["is_evidence_bearing"] and item["score"] >= threshold
            ][:max_verified_pages]
        else:
            selected_pages = selected_pages[:max_verified_pages]

        scored_pages: list[dict[str, Any]] = []
        for page_number in compare_pages:
            assessment = assessment_by_page.get(page_number, {})
            page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
            scored_pages.append(
                {
                    "page": page_number,
                    "score": float(assessment.get("score", 0.0) or 0.0),
                    "decision": page_number in selected_pages,
                    "reason": assessment.get("reason") or "not_selected_by_listwise_verifier",
                    "evidence_score": float(assessment.get("evidence_score", 0.0) or 0.0),
                    "framing_penalty": float(assessment.get("framing_penalty", 0.0) or 0.0),
                    "is_evidence_bearing": bool(assessment.get("is_evidence_bearing")),
                    "evidence_signals": assessment.get("evidence_signals") or "",
                    "excerpt": _truncate_prompt_text(page_text, 280),
                    "verification_mode": "listwise_evidence",
                }
            )
        for page_number in candidate_pages[compare_limit:]:
            page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
            scored_pages.append(
                {
                    "page": page_number,
                    "score": 0.0,
                    "decision": False,
                    "reason": "not_compared_outside_top_k",
                    "evidence_score": 0.0,
                    "framing_penalty": 0.0,
                    "is_evidence_bearing": False,
                    "evidence_signals": "",
                    "excerpt": _truncate_prompt_text(page_text, 280),
                    "verification_mode": "listwise_evidence",
                }
            )
        scored_pages.sort(key=lambda item: (-item["score"], item["page"]))
        return selected_pages, scored_pages
    except Exception as exc:
        fallback_pages, fallback_details = _openai_vision_verify(
            pdf_path=pdf_path,
            cid=cid,
            sid=sid,
            topic=topic,
            metric=metric,
            candidate_pages=candidate_pages,
            page_texts=page_texts,
            verifier_runtime=verifier_runtime,
            model=model,
            page_dpi=page_dpi,
            max_verified_pages=max_verified_pages,
        )
        enriched_fallback_details = []
        for detail in fallback_details:
            enriched_fallback_details.append(
                {
                    **detail,
                    "verification_mode": "single_page_fallback",
                    "fallback_reason": str(exc),
                }
            )
        return fallback_pages, enriched_fallback_details


def _rerank_candidate_pages_by_text(
    *,
    topic: str | None,
    metric: str | None,
    candidate_sections: list[dict[str, Any]],
    page_texts: list[str],
    max_pages_per_section: int,
    neighbor_page_range: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    query = _section_query(topic, metric)
    page_details: list[dict[str, Any]] = []
    ranked_pages: list[tuple[float, int, dict[str, Any]]] = []
    clamped_neighbor_range = max(0, neighbor_page_range)

    for section in candidate_sections:
        start = section.get("pdf_page_start")
        end = section.get("pdf_page_end")
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        local_ranked: list[tuple[float, int, dict[str, Any]]] = []
        section_query = " ".join(
            part for part in (query, section.get("section_number"), section.get("title")) if part
        )
        selection_score = float(section.get("score", 0.0) or 0.0)

        def _score_page(page_number: int) -> tuple[float, dict[str, Any]]:
            page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
            metric_score = _similarity(query, page_text[:6000])
            section_score = _similarity(section_query, page_text[:6000])
            combined_score = (0.65 * metric_score) + (0.25 * section_score) + (0.10 * selection_score)
            detail = {
                "page": page_number,
                "score": round(combined_score, 6),
                "metric_score": round(metric_score, 6),
                "section_score": round(section_score, 6),
                "section_rank": section.get("rank"),
                "section_title": section.get("title"),
            }
            return combined_score, detail

        for page_number in range(max(1, start), min(len(page_texts), end) + 1):
            combined_score, detail = _score_page(page_number)
            local_ranked.append((combined_score, page_number, detail))

        local_ranked.sort(key=lambda item: (-item[0], item[1]))
        seed_candidates = local_ranked[:max_pages_per_section]
        ranked_pages.extend(seed_candidates)

        if clamped_neighbor_range <= 0:
            continue

        for seed_score, seed_page, seed_detail in seed_candidates[: min(NEIGHBOR_PAGE_SEED_COUNT, len(seed_candidates))]:
            ranked_pages.append(
                (
                    seed_score,
                    seed_page,
                    {
                        **seed_detail,
                        "candidate_source": "seed",
                        "seed_page": seed_page,
                        "distance_from_seed": 0,
                        "neighbor_page_range": clamped_neighbor_range,
                    },
                )
            )
            for distance in range(1, clamped_neighbor_range + 1):
                proximity_bonus = 0.05 * ((clamped_neighbor_range + 1 - distance) / (clamped_neighbor_range + 1))
                for neighbor_page in (seed_page - distance, seed_page + distance):
                    if not (1 <= neighbor_page <= len(page_texts)):
                        continue
                    neighbor_score, neighbor_detail = _score_page(neighbor_page)
                    ranked_pages.append(
                        (
                            neighbor_score + proximity_bonus,
                            neighbor_page,
                            {
                                **neighbor_detail,
                                "candidate_source": "neighbor_window",
                                "seed_page": seed_page,
                                "distance_from_seed": distance,
                                "neighbor_page_range": clamped_neighbor_range,
                                "proximity_bonus": round(proximity_bonus, 6),
                            },
                        )
                    )

    ranked_pages.sort(key=lambda item: (-item[0], item[1]))
    selected_pages: list[int] = []
    seen_pages: set[int] = set()
    for _, page_number, detail in ranked_pages:
        if page_number in seen_pages:
            continue
        selected_pages.append(page_number)
        page_details.append(detail)
        seen_pages.add(page_number)
    return selected_pages, page_details


def _select_sections_by_vlm(
    *,
    vlm_client: Any,
    model: str,
    cid: str,
    sid: str,
    topic: str | None,
    metric: str | None,
    toc_entries: list[dict[str, Any]],
    max_sections: int,
    provider: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not toc_entries:
        return [], {"method": "vlm", "selected_count": 0, "reason": "no_toc_entries"}

    cache_file = _vlm_section_reasoner_cache_file(
        cid=cid,
        sid=sid,
        provider=provider,
        model=model,
    )
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        prompt_entries = _build_prompt_entries(topic=topic, metric=metric, toc_entries=toc_entries)
        prompt = (
            "You are selecting table-of-contents sections that are most likely to contain direct evidence for one ESG metric. "
            "Your job is not to pick broad framing sections. Your job is to pick the most disclosure-bearing section titles.\n\n"
            f"Topic: {topic or ''}\n"
            f"Metric: {metric or ''}\n"
            f"Maximum sections to select: {max_sections}\n"
            f"Prompt version: {SECTION_REASONER_PROMPT_VERSION}\n\n"
            "Selection rules:\n"
            "1. Prefer sections that are likely to contain the concrete disclosure itself, such as emissions, safety incidents, energy use, waste, water, labor, or metric-specific operational reporting.\n"
            "2. Down-rank generic framing or boilerplate sections such as TCFD, ESG highlights, governance, ethical business conduct, policy, strategy, overview, CEO/chair letters, awards, recognition, and about-this-report pages, unless the metric explicitly targets those topics.\n"
            "3. When a broad umbrella section and a narrower operational subsection both look plausible, choose the narrower operational subsection.\n"
            "4. Use the provided title_match_hint and generic_section_flag as hints, but correct them if the title semantics make a better choice obvious.\n"
            "5. If no section looks likely to contain the actual disclosure, return an empty list instead of selecting a framing section.\n\n"
            f"ToC entries (JSON): {json.dumps(prompt_entries, ensure_ascii=False)}\n\n"
            "Return JSON only in this schema: "
            '{"selected_sections": [{"rank": 0, "confidence": 0.95, "reason": "..."}], "overall_reason": "..."}'
        )
        response = vlm_client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful ESG retrieval planner. "
                        "Given a metric description and table-of-contents candidates, choose the most relevant sections to inspect."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_completion_tokens=500,
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        payload["available_entry_count"] = len(toc_entries)
        payload["truncated_entry_count"] = max(0, len(toc_entries) - len(prompt_entries))
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    selected_sections: list[dict[str, Any]] = []
    selected_ranks: list[int] = []
    toc_entries_by_rank = {
        int(entry["rank"]): entry for entry in toc_entries if isinstance(entry.get("rank"), int)
    }
    for item in payload.get("selected_sections", []):
        try:
            rank = int(item.get("rank"))
        except (TypeError, ValueError):
            continue
        if rank in selected_ranks or rank not in toc_entries_by_rank:
            continue
        section = dict(toc_entries_by_rank[rank])
        try:
            confidence = float(item.get("confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        section["score"] = round(confidence, 6)
        section["selection_reason"] = str(item.get("reason") or "")
        selected_sections.append(section)
        selected_ranks.append(rank)
        if len(selected_sections) >= max_sections:
            break

    details = {
        "method": "vlm",
        "selected_count": len(selected_sections),
        "selected_ranks": selected_ranks,
        "overall_reason": payload.get("overall_reason"),
        "available_entry_count": payload.get("available_entry_count", len(toc_entries)),
        "truncated_entry_count": payload.get("truncated_entry_count", 0),
        "prompt_version": SECTION_REASONER_PROMPT_VERSION,
    }
    return selected_sections, details


def _section_page_text(entry: dict[str, Any], page_texts: list[str], *, max_chars: int = 12000) -> str:
    start = entry.get("pdf_page_start")
    end = entry.get("pdf_page_end")
    if not isinstance(start, int) or not isinstance(end, int):
        return ""
    start_index = max(1, start) - 1
    end_index = min(len(page_texts), end)
    if start_index >= end_index:
        return ""
    combined = "\n".join(page_texts[start_index:end_index])
    return combined[:max_chars]


def _augment_candidate_sections(
    *,
    sid: str,
    topic: str | None,
    metric: str | None,
    toc_entries: list[dict[str, Any]],
    selected_sections: list[dict[str, Any]],
    section_reasoner_details: dict[str, Any],
    page_texts: list[str],
    max_sections: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    query = _section_query(topic, metric)
    normalized_sid = str(sid or "").strip().lower()
    unique_by_rank: dict[int, dict[str, Any]] = {}
    augmentation_notes: list[dict[str, Any]] = []

    def _entry_identity(entry: dict[str, Any]) -> tuple[str, int | None, int | None]:
        return (
            _normalize_text(entry.get("title")),
            entry.get("pdf_page_start") if isinstance(entry.get("pdf_page_start"), int) else None,
            entry.get("pdf_page_end") if isinstance(entry.get("pdf_page_end"), int) else None,
        )

    def _add_section(section: dict[str, Any], *, source: str, reason: str, score: float | None = None) -> bool:
        rank = section.get("rank")
        if not isinstance(rank, int) or rank in unique_by_rank:
            return False
        section_copy = dict(section)
        section_copy["selection_source"] = source
        section_copy["selection_reason"] = reason
        if score is not None:
            section_copy["score"] = round(score, 6)
        elif "score" not in section_copy:
            section_copy["score"] = 0.0
        unique_by_rank[rank] = section_copy
        augmentation_notes.append(
            {
                "rank": rank,
                "title": section_copy.get("title"),
                "source": source,
                "reason": reason,
                "score": section_copy.get("score"),
            }
        )
        return True

    for section in selected_sections:
        _add_section(
            section,
            source=str(section.get("selection_source") or section_reasoner_details.get("method") or "reasoner"),
            reason=str(section.get("selection_reason") or "selected_by_reasoner"),
            score=float(section.get("score", 0.0) or 0.0),
        )

    if not unique_by_rank:
        rescue_sections = _score_toc_sections(topic, metric, toc_entries, max(HEURISTIC_RESCUE_SECTION_LIMIT, max_sections))
        seen_rescue_identities: set[tuple[str, int | None, int | None]] = set()
        for rescue_section in rescue_sections:
            identity = _entry_identity(rescue_section)
            if identity in seen_rescue_identities:
                continue
            seen_rescue_identities.add(identity)
            _add_section(
                rescue_section,
                source="heuristic_rescue",
                reason="heuristic rescue after empty VLM section selection",
                score=float(rescue_section.get("score", 0.0) or 0.0),
            )
            if len(seen_rescue_identities) >= HEURISTIC_RESCUE_SECTION_LIMIT:
                break

    deduped_entries: list[dict[str, Any]] = []
    seen_entry_identities: set[tuple[str, int | None, int | None]] = set()
    for entry in sorted(
        (entry for entry in toc_entries if isinstance(entry.get("rank"), int)),
        key=lambda entry: (
            int(entry.get("pdf_page_start") or 10**9),
            int(entry.get("pdf_page_end") or 10**9),
            int(entry["rank"]),
        ),
    ):
        identity = _entry_identity(entry)
        if identity in seen_entry_identities:
            continue
        seen_entry_identities.add(identity)
        deduped_entries.append(entry)
    sorted_entries = deduped_entries
    entry_index_by_rank = {int(entry["rank"]): index for index, entry in enumerate(sorted_entries)}

    for entry in toc_entries:
        title = _normalize_text(entry.get("title"))
        if not any(cue in title for cue in SASB_MAPPING_TITLE_CUES):
            continue
        section_text = _section_page_text(entry, page_texts).lower()
        sid_hit = bool(normalized_sid) and normalized_sid in section_text
        section_overlap = _similarity(query, section_text[:8000]) if section_text else 0.0
        if not sid_hit and section_overlap < 0.04:
            continue
        mirror_score = 0.92 if sid_hit else max(0.12, section_overlap)
        mirror_reason = (
            f"SASB mapping mirror matched metric code {sid}"
            if sid_hit
            else "SASB mapping mirror matched metric/topic text"
        )
        _add_section(
            entry,
            source="sasb_mapping_mirror",
            reason=mirror_reason,
            score=mirror_score,
        )

    base_sections = list(unique_by_rank.values())
    for base_section in base_sections:
        rank = base_section.get("rank")
        if not isinstance(rank, int):
            continue
        index = entry_index_by_rank.get(rank)
        if index is None:
            continue
        start = base_section.get("pdf_page_start")
        end = base_section.get("pdf_page_end")
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        page_span = max(0, end - start + 1)
        if page_span > SECTION_SHORT_SPAN_THRESHOLD:
            continue

        added_neighbors = 0
        for offset in SECTION_NEIGHBOR_OFFSETS:
            neighbor_index = index + offset
            if neighbor_index < 0 or neighbor_index >= len(sorted_entries):
                continue
            neighbor = sorted_entries[neighbor_index]
            neighbor_rank = neighbor.get("rank")
            if not isinstance(neighbor_rank, int) or neighbor_rank in unique_by_rank:
                continue
            neighbor_start = neighbor.get("pdf_page_start")
            neighbor_end = neighbor.get("pdf_page_end")
            if not isinstance(neighbor_start, int) or not isinstance(neighbor_end, int):
                continue
            page_gap = max(0, neighbor_start - end) if offset > 0 else max(0, start - neighbor_end)
            if page_gap > SECTION_NEIGHBOR_MAX_PAGE_GAP:
                continue
            title_overlap = _similarity(query, " ".join(
                part for part in (neighbor.get("section_number"), neighbor.get("title")) if part
            ))
            text_overlap = _similarity(query, _section_page_text(neighbor, page_texts, max_chars=6000))
            if _is_generic_section_title(neighbor.get("title")) and max(title_overlap, text_overlap) < 0.08:
                continue
            if offset not in {-1, 1} and max(title_overlap, text_overlap) < 0.03:
                continue
            neighbor_score = max(
                0.08,
                (0.55 * text_overlap) + (0.35 * title_overlap) + (0.10 * float(base_section.get("score", 0.0) or 0.0)),
            )
            was_added = _add_section(
                neighbor,
                source="toc_neighbor",
                reason=(
                    f"nearby section neighbor from rank {rank} within {page_gap} pages"
                ),
                score=neighbor_score,
            )
            if was_added:
                added_neighbors += 1
            if added_neighbors >= SECTION_NEIGHBOR_MAX_ADDITIONS:
                break

    augmented_sections = sorted(
        unique_by_rank.values(),
        key=lambda section: (
            -float(section.get("score", 0.0) or 0.0),
            int(section.get("pdf_page_start") or 10**9),
            int(section.get("rank") or 10**9),
        ),
    )
    updated_details = dict(section_reasoner_details)
    updated_details["selected_count"] = len(augmented_sections)
    updated_details["selected_ranks"] = [section.get("rank") for section in augmented_sections]
    updated_details["augmentation_notes"] = augmentation_notes
    return augmented_sections, updated_details


def main() -> int:
    args = _apply_run_profile(parse_args())
    verifier_runtime = _resolve_verifier_runtime(args.verifier, args.model)
    proposal_verifier_method = _proposal_verifier_method_label(args, verifier_runtime)

    vlm_client: Any | None = None
    vlm_runtime = _empty_vlm_runtime(args.model)
    if _uses_vlm(args):
        vlm_client, vlm_runtime = build_vlm_client(args.model, propagate=True)

    records = _load_manifest_records(args.split, args.language, args.manifest_path)
    grouped = _group_records_by_doc(records)
    selected_docs = _select_documents(grouped, args.cid, args.limit_docs)
    if not selected_docs:
        raise SystemExit("No matching documents found in manifest.")

    run_id = datetime.now(timezone.utc).strftime("task1_vlm_toc_%Y%m%dT%H%M%SZ")
    run_dir = args.output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "language": args.language,
        "manifest_path": str(args.manifest_path.resolve()) if args.manifest_path else None,
        "cids": args.cid,
        "sids": args.sid,
        "limit_docs": args.limit_docs,
        "run_profile": args.run_profile,
        "profile_overrides": getattr(args, "profile_overrides", {}),
        "pipeline_family": "vlm_guided_toc_retrieval",
        "method_label": _proposal_method_label(args, verifier_runtime),
        "locator_method": args.locator_method,
        "extractor_method": args.extractor_method,
        "hierarchy_method": args.hierarchy_method,
        "toc_locator_method": args.locator_method,
        "toc_extractor_method": args.extractor_method,
        "toc_hierarchy_method": args.hierarchy_method,
        "section_reasoner_method": _section_reasoner_method(args.section_reasoner),
        "candidate_expansion_method": (
            "toc_section_text_overlap_neighbor_window"
            if args.page_reranker == "text_overlap" and args.neighbor_page_range > 0
            else "toc_section_text_overlap_rerank"
            if args.page_reranker == "text_overlap"
            else "toc_section_window"
        ),
        "fallback_method": "full_document_lexical_search",
        "max_sections": args.max_sections,
        "max_pages_per_section": args.max_pages_per_section,
        "max_verified_pages": args.max_verified_pages,
        "max_toc_search_pages": args.max_toc_search_pages,
        "document_loader_method": args.document_loader_method,
        "section_reasoner": args.section_reasoner,
        "page_reranker": args.page_reranker,
        "neighbor_page_range": args.neighbor_page_range,
        "section_local_expansion": args.section_local_expansion,
        "section_local_expansion_method": _section_local_expansion_method(args.section_local_expansion),
        "section_local_max_sections": args.section_local_max_sections,
        "section_local_max_scope_pages": args.section_local_max_scope_pages,
        "section_local_max_selected_pages": args.section_local_max_selected_pages,
        "verifier": args.verifier,
        "verifier_mode": args.verifier_mode,
        "verifier_compare_top_k": args.verifier_compare_top_k,
        "verifier_prompt_version": LISTWISE_VERIFIER_PROMPT_VERSION if args.verifier_mode == "listwise_evidence" else "",
        "verifier_method": proposal_verifier_method if args.verifier == "openai_vision" else "heuristic",
        "requested_model": args.model,
        "model": vlm_runtime.get("effective_model") or verifier_runtime["effective_model"],
        "page_dpi": args.page_dpi,
        "vlm_provider": vlm_runtime.get("provider"),
        "vlm_endpoint_alias": vlm_runtime.get("endpoint_source"),
        "vlm_api_key_alias": vlm_runtime.get("api_key_source"),
        "vlm_deployment": vlm_runtime.get("deployment"),
        "verifier_provider": verifier_runtime["provider"],
        "verifier_endpoint_alias": verifier_runtime["endpoint_source"],
        "verifier_api_key_alias": verifier_runtime["api_key_source"],
        "verifier_deployment": verifier_runtime["deployment"],
        "resolved_vlm_env": {
            "provider": vlm_runtime.get("provider"),
            "endpoint_source": vlm_runtime.get("endpoint_source"),
            "api_key_source": vlm_runtime.get("api_key_source"),
            "deployment_source": vlm_runtime.get("deployment_source"),
            "endpoint_required": vlm_runtime.get("endpoint_required"),
            "vlm_ready": vlm_runtime.get("vlm_ready"),
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"run_dir={run_dir} language={args.language} documents={len(selected_docs)} "
        f"records={sum(len(doc_records) for _, doc_records in selected_docs)}",
        flush=True,
    )

    document_results: list[dict[str, Any]] = []
    all_metric_rows: list[dict[str, Any]] = []
    requested_sids = {str(value) for value in args.sid if str(value).strip()}

    for doc_index, (doc_id, doc_records) in enumerate(selected_docs, start=1):
        filtered_doc_records = [
            record for record in doc_records
            if not requested_sids or str(record.get("sid")) in requested_sids
        ]
        if not filtered_doc_records:
            continue

        print(
            f"document_start={doc_index}/{len(selected_docs)} doc_id={doc_id} metrics={len(filtered_doc_records)}",
            flush=True,
        )

        first = filtered_doc_records[0]
        pdf_path = _resolve_path(first.get("pdf_path"))
        if pdf_path is None or not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found for {doc_id}: {first.get('pdf_path')}")

        page_texts = _load_page_texts(pdf_path)
        toc_entries, toc_selection_details = _select_toc_entries(
            pdf_path=pdf_path,
            total_pages=len(page_texts),
            args=args,
            vlm_runtime=vlm_runtime,
        )
        metric_results: list[dict[str, Any]] = []
        for record in sorted(filtered_doc_records, key=lambda item: str(item.get("sid"))):
            if args.section_reasoner == "heuristic":
                candidate_sections = _score_toc_sections(
                    record.get("topic"),
                    record.get("metric"),
                    toc_entries,
                    args.max_sections,
                )
                section_reasoner_details = {
                    "method": "heuristic",
                    "selected_count": len(candidate_sections),
                }
            else:
                candidate_sections, section_reasoner_details = _select_sections_by_vlm(
                    vlm_client=vlm_client,
                    model=str(vlm_runtime.get("effective_model") or ""),
                    cid=str(record.get("cid")),
                    sid=str(record.get("sid")),
                    topic=record.get("topic"),
                    metric=record.get("metric"),
                    toc_entries=toc_entries,
                    max_sections=args.max_sections,
                    provider=str(vlm_runtime.get("provider") or "unknown"),
                )

            candidate_sections, section_reasoner_details = _augment_candidate_sections(
                sid=str(record.get("sid") or ""),
                topic=record.get("topic"),
                metric=record.get("metric"),
                toc_entries=toc_entries,
                selected_sections=candidate_sections,
                section_reasoner_details=section_reasoner_details,
                page_texts=page_texts,
                max_sections=args.max_sections,
            )

            candidate_page_details: list[dict[str, Any]] = []
            if args.page_reranker == "text_overlap":
                candidate_pages, candidate_page_details = _rerank_candidate_pages_by_text(
                    topic=record.get("topic"),
                    metric=record.get("metric"),
                    candidate_sections=candidate_sections,
                    page_texts=page_texts,
                    max_pages_per_section=args.max_pages_per_section,
                    neighbor_page_range=args.neighbor_page_range,
                )
            else:
                candidate_pages = _expand_candidate_pages(
                    candidate_sections,
                    len(page_texts),
                    args.max_pages_per_section,
                )
            locator_source = "toc"
            pre_expansion_candidate_pages = list(candidate_pages)
            pre_expansion_candidate_page_details = [dict(detail) for detail in candidate_page_details]
            section_local_expansion_details: dict[str, Any] = {
                "enabled": args.section_local_expansion == "vlm",
                "method": _section_local_expansion_method(args.section_local_expansion) or "none",
                "applied": False,
            }
            if not candidate_pages:
                candidate_pages = _fallback_candidate_pages(
                    record.get("topic"),
                    record.get("metric"),
                    page_texts,
                    args.max_verified_pages,
                )
                locator_source = "full_document_fallback"
            elif args.section_local_expansion == "vlm":
                candidate_pages, candidate_page_details, section_local_expansion_details = _expand_candidate_pages_by_vlm_section_local(
                    pdf_path=pdf_path,
                    cid=str(record.get("cid")),
                    sid=str(record.get("sid")),
                    topic=record.get("topic"),
                    metric=record.get("metric"),
                    candidate_sections=candidate_sections,
                    candidate_pages=candidate_pages,
                    candidate_page_details=candidate_page_details,
                    page_texts=page_texts,
                    vlm_client=vlm_client,
                    provider=str(vlm_runtime.get("provider") or "unknown"),
                    model=str(vlm_runtime.get("effective_model") or ""),
                    page_dpi=args.page_dpi,
                    max_sections=args.section_local_max_sections,
                    max_scope_pages=args.section_local_max_scope_pages,
                    max_selected_pages=args.section_local_max_selected_pages,
                )

            post_expansion_candidate_pages = list(candidate_pages)

            if args.verifier == "heuristic":
                predicted_pages, verifier_details = _heuristic_verify(
                    topic=record.get("topic"),
                    metric=record.get("metric"),
                    candidate_pages=candidate_pages,
                    candidate_sections=candidate_sections,
                    page_texts=page_texts,
                    max_verified_pages=args.max_verified_pages,
                )
            else:
                if args.verifier_mode == "single_page":
                    predicted_pages, verifier_details = _openai_vision_verify(
                        pdf_path=pdf_path,
                        cid=str(record.get("cid")),
                        sid=str(record.get("sid")),
                        topic=record.get("topic"),
                        metric=record.get("metric"),
                        candidate_pages=candidate_pages,
                        page_texts=page_texts,
                        verifier_runtime=verifier_runtime,
                        model=str(verifier_runtime["effective_model"]),
                        page_dpi=args.page_dpi,
                        max_verified_pages=args.max_verified_pages,
                    )
                else:
                    predicted_pages, verifier_details = _openai_vision_verify_listwise(
                        pdf_path=pdf_path,
                        cid=str(record.get("cid")),
                        sid=str(record.get("sid")),
                        topic=record.get("topic"),
                        metric=record.get("metric"),
                        candidate_pages=candidate_pages,
                        candidate_sections=candidate_sections,
                        candidate_page_details=candidate_page_details,
                        page_texts=page_texts,
                        verifier_runtime=verifier_runtime,
                        model=str(verifier_runtime["effective_model"]),
                        page_dpi=args.page_dpi,
                        max_verified_pages=args.max_verified_pages,
                        compare_top_k=args.verifier_compare_top_k,
                    )

            gold_pages = sorted(
                page_info["page"]
                for page_info in record.get("gold_pages", [])
                if isinstance(page_info.get("page"), int)
            )
            scores = _score_prediction(predicted_pages, gold_pages)
            metric_result = {
                "sid": record.get("sid"),
                "topic": record.get("topic"),
                "metric": record.get("metric"),
                "gold_pages": gold_pages,
                "candidate_sections": candidate_sections,
                "candidate_pages": candidate_pages,
                "pre_expansion_candidate_pages": pre_expansion_candidate_pages,
                "post_expansion_candidate_pages": post_expansion_candidate_pages,
                "predicted_pages": predicted_pages,
                "locator_source": locator_source,
                "section_reasoner": args.section_reasoner,
                "section_reasoner_method": _section_reasoner_method(args.section_reasoner),
                "section_reasoner_details": section_reasoner_details,
                "section_local_expansion": args.section_local_expansion,
                "section_local_expansion_method": _section_local_expansion_method(args.section_local_expansion) or "none",
                "section_local_expansion_details": section_local_expansion_details,
                "pre_expansion_candidate_page_details": pre_expansion_candidate_page_details,
                "candidate_page_details": candidate_page_details,
                "verifier": args.verifier,
                "verifier_mode": args.verifier_mode,
                "verifier_method": proposal_verifier_method if args.verifier == "openai_vision" else "heuristic",
                "verifier_details": verifier_details,
                "scores": scores,
            }
            metric_results.append(metric_result)
            all_metric_rows.append(metric_result)

        toc_pages = toc_selection_details.get("toc_pages") or []
        document_results.append(
            {
                "doc_id": doc_id,
                "cid": first.get("cid"),
                "pdf_path": first.get("pdf_path"),
                "toc_entry_count": len(toc_entries),
                "toc_entries": toc_entries,
                "toc_selection": toc_selection_details,
                "toc_first_page": toc_pages[0] if toc_pages else None,
                "toc_last_page": toc_pages[-1] if toc_pages else None,
                "metrics": metric_results,
                "summary": _macro_average(metric_results),
            }
        )
        print(
            f"document_done={doc_index}/{len(selected_docs)} doc_id={doc_id} metrics={len(metric_results)} "
            f"macro_f1={_macro_average(metric_results).get('f1', 0.0):.3f}",
            flush=True,
        )

    if requested_sids and not document_results:
        raise SystemExit(f"No matching metric ids found for --sid: {sorted(requested_sids)}")

    summary = {
        "run_id": run_id,
        "split": args.split,
        "language": args.language,
        "documents": len(document_results),
        "metrics": len(all_metric_rows),
        "macro": _macro_average(all_metric_rows),
    }
    results_payload = {
        "config": config_payload,
        "summary": summary,
        "documents": document_results,
    }

    (run_dir / "results.json").write_text(json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"run_dir={run_dir}")
    print(f"documents={summary['documents']} metrics={summary['metrics']}")
    print(
        "macro_precision={precision:.3f} macro_recall={recall:.3f} macro_f1={f1:.3f}".format(
            precision=summary["macro"]["precision"],
            recall=summary["macro"]["recall"],
            f1=summary["macro"]["f1"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())