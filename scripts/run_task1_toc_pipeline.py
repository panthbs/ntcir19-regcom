#!/usr/bin/env python3
"""Run a ToC-first RegCOM Task 1 retrieval pipeline from canonical manifests.

Pipeline:
    raw release PDF -> normalized manifest -> ToC locator -> verifier -> run report

The default verifier is an offline heuristic so the pipeline is executable without
external credentials. When ``--verifier openai_vision`` is used, each candidate page
is rendered and verified with a vision model via the OpenAI-compatible client.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[1]
for _path in (_BOOTSTRAP_REPO_ROOT, _BOOTSTRAP_REPO_ROOT / "research/core/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from config.settings import settings
from lsr.hierarchy.toc_pipeline import ToCPipeline

try:
    from _vlm_env import resolve_vlm_runtime_config
except ImportError:
    from research.regcom.scripts._vlm_env import resolve_vlm_runtime_config


LANGUAGES = ("english", "chinese", "french", "japanese", "korean", "thai")
STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "into",
    "are",
    "was",
    "were",
    "not",
    "but",
    "all",
    "our",
    "their",
    "your",
    "about",
    "description",
    "approach",
    "policy",
    "policies",
    "procedures",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a ToC-first RegCOM Task 1 pipeline.")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--language", choices=LANGUAGES, default="english")
    parser.add_argument(
        "--manifest-path",
        type=Path,
        help="Optional explicit subtask1 manifest path. Overrides --split/--language manifest resolution.",
    )
    parser.add_argument(
        "--cid",
        action="append",
        default=[],
        help="Restrict to one or more document ids (repeatable, stem without .pdf).",
    )
    parser.add_argument(
        "--limit-docs",
        type=int,
        default=1,
        help="Maximum number of documents to process when --cid is not provided.",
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
        "--verifier",
        choices=("heuristic", "openai_vision"),
        default="heuristic",
        help="Verification backend after ToC localization.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", ""),
        help="Optional model override for openai_vision; defaults to the resolved deployment.",
    )
    parser.add_argument("--page-dpi", type=int, default=150, help="Render DPI for page images when using openai_vision.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.regcom_task1_runs_dir,
        help="Directory under which run artifacts will be written.",
    )
    return parser.parse_args()


def _resolve_path(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    candidate = Path(path_text)
    if candidate.is_absolute():
        return candidate
    return settings.repo_root / candidate


def _normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


def _sanitize_cache_component(text: str | None) -> str:
    normalized = _normalize_text(text)
    compact = re.sub(r"[^a-z0-9._-]+", "_", normalized)
    return compact.strip("_") or "default"


def _tokenize(text: str | None) -> list[str]:
    normalized = _normalize_text(text)
    tokens = re.findall(r"\w+", normalized, flags=re.UNICODE)
    return [token for token in tokens if len(token) > 2 and token not in STOPWORDS]


def _char_ngrams(text: str | None, n: int = 3) -> set[str]:
    normalized = re.sub(r"\s+", "", _normalize_text(text))
    if not normalized:
        return set()
    if len(normalized) <= n:
        return {normalized}
    return {normalized[index : index + n] for index in range(len(normalized) - n + 1)}


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _similarity(query: str, text: str) -> float:
    query_ngrams = _char_ngrams(query)
    text_ngrams = _char_ngrams(text)
    token_overlap = _jaccard(set(_tokenize(query)), set(_tokenize(text)))
    return (0.65 * _jaccard(query_ngrams, text_ngrams)) + (0.35 * token_overlap)


def _is_informative_toc_title(title: str | None) -> bool:
    normalized = _normalize_text(title)
    if not normalized:
        return False
    if normalized in {"page", "pages", "•", "-"}:
        return False
    tokens = [token for token in _tokenize(normalized) if token not in {"page", "pages"}]
    compact = re.sub(r"[^\w]+", "", normalized, flags=re.UNICODE)
    if len(compact) < 4:
        return False
    return bool(tokens) or len(compact) >= 8


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_manifest_records(split: str, language: str, manifest_path: Path | None = None) -> list[dict[str, Any]]:
    manifest_path = manifest_path or (settings.regcom_task1_by_language_manifests_dir / language / f"subtask1_{split}.jsonl")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return _load_jsonl(manifest_path)


def _group_records_by_doc(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["doc_id"], []).append(record)
    return grouped


def _select_documents(
    grouped: dict[str, list[dict[str, Any]]], requested_cids: list[str], limit_docs: int
) -> list[tuple[str, list[dict[str, Any]]]]:
    requested = {_normalize_text(cid) for cid in requested_cids}
    items = sorted(grouped.items(), key=lambda item: (item[1][0].get("cid") or "", item[0]))
    if requested:
        items = [item for item in items if _normalize_text(item[1][0].get("cid")) in requested]
    elif limit_docs > 0:
        items = items[:limit_docs]
    return items


def _load_page_texts(pdf_path: Path) -> list[str]:
    texts: list[str] = []
    with fitz.open(pdf_path) as document:
        for page in document:
            texts.append(page.get_text("text") or "")
    return texts


def _normalize_toc_entries(entries: list[Any], total_pages: int) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        title = getattr(entry, "title", "") or ""
        if not _is_informative_toc_title(title):
            continue
        page_number = getattr(entry, "page_number", None)
        if not isinstance(page_number, int):
            continue
        start = getattr(entry, "pdf_page_start", None)
        end = getattr(entry, "pdf_page_end", None)
        if not isinstance(start, int):
            start = page_number
        if not isinstance(end, int):
            end = start
        start = max(1, min(start, total_pages))
        end = max(start, min(end, total_pages))
        normalized.append(
            {
                "rank": index,
                "title": title,
                "section_number": getattr(entry, "section_number", "") or "",
                "page_label": getattr(entry, "page_label", "") or "",
                "page_number": page_number,
                "pdf_page_start": start,
                "pdf_page_end": end,
                "level": getattr(entry, "level", None),
            }
        )
    return normalized


def _score_toc_sections(
    topic: str | None, metric: str | None, toc_entries: list[dict[str, Any]], max_sections: int
) -> list[dict[str, Any]]:
    query = " ".join(part for part in (topic, metric) if part)
    scored = []
    for entry in toc_entries:
        score = _similarity(query, entry["title"])
        if score > 0:
            scored.append({**entry, "score": round(score, 6)})
    scored.sort(key=lambda item: (-item["score"], item["pdf_page_start"], item["rank"]))
    if scored and scored[0]["score"] >= 0.02:
        return scored[:max_sections]
    return []


def _expand_candidate_pages(
    sections: list[dict[str, Any]], total_pages: int, max_pages_per_section: int
) -> list[int]:
    pages: list[int] = []
    for section in sections:
        start = max(1, section["pdf_page_start"])
        end = min(total_pages, section["pdf_page_end"])
        for page_number in range(start, min(end, start + max_pages_per_section - 1) + 1):
            pages.append(page_number)
    return sorted(set(pages))


def _fallback_candidate_pages(topic: str | None, metric: str | None, page_texts: list[str], max_pages: int) -> list[int]:
    query = " ".join(part for part in (topic, metric) if part)
    scored = []
    for page_number, page_text in enumerate(page_texts, start=1):
        score = _similarity(query, page_text[:4000])
        if score > 0:
            scored.append((page_number, score))
    scored.sort(key=lambda item: (-item[1], item[0]))
    return [page_number for page_number, _ in scored[:max_pages]]


def _heuristic_verify(
    *,
    topic: str | None,
    metric: str | None,
    candidate_pages: list[int],
    candidate_sections: list[dict[str, Any]],
    page_texts: list[str],
    max_verified_pages: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    section_context = " ".join(section["title"] for section in candidate_sections)
    query = " ".join(part for part in (topic, metric, section_context) if part)
    scored_pages: list[dict[str, Any]] = []
    for page_number in candidate_pages:
        page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
        score = _similarity(query, page_text[:6000])
        scored_pages.append(
            {
                "page": page_number,
                "score": round(score, 6),
                "excerpt": _normalize_text(page_text)[:280],
                "decision": score > 0,
                "reason": "heuristic lexical overlap",
            }
        )
    scored_pages.sort(key=lambda item: (-item["score"], item["page"]))
    if not scored_pages:
        return [], []

    best_score = scored_pages[0]["score"]
    cutoff = max(0.02, best_score * 0.55)
    selected = [item for item in scored_pages if item["score"] >= cutoff][:max_verified_pages]
    selected_pages = {item["page"] for item in selected}
    for item in scored_pages:
        item["decision"] = item["page"] in selected_pages
    return sorted(selected_pages), scored_pages


def _render_page_image(pdf_path: Path, page_number: int, page_dpi: int) -> tuple[Path, str]:
    image_dir = settings.regcom_task1_vlm_cache_dir / "page_images" / pdf_path.stem
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"page_{page_number:04d}.png"
    if not image_path.exists():
        zoom = page_dpi / 72.0
        with fitz.open(pdf_path) as document:
            page = document[page_number - 1]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pixmap.save(str(image_path))
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return image_path, encoded


def _resolve_verifier_runtime(verifier: str, requested_model: str | None) -> dict[str, Any]:
    requested_model_text = (requested_model or "").strip()
    runtime: dict[str, Any] = {
        "method_label": verifier,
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
        "vlm_ready": False,
        "propagated": False,
    }
    if verifier != "openai_vision":
        return runtime

    resolved = resolve_vlm_runtime_config(propagate=True)
    provider = str(resolved.get("provider") or "openai")
    endpoint = str(resolved.get("endpoint") or "")
    api_key = str(resolved.get("api_key") or "")
    deployment = str(resolved.get("deployment") or "")
    endpoint_source = str(resolved.get("endpoint_source") or "")
    api_key_source = str(resolved.get("api_key_source") or "")
    deployment_source = str(resolved.get("deployment_source") or "")
    endpoint_required = bool(resolved.get("endpoint_required"))
    propagated = bool(resolved.get("propagated"))

    if not api_key:
        raise RuntimeError(
            "No API key configured for --verifier openai_vision. "
            "Set GPT_54_KEY, AZURE_OPENAI_API_KEY, or OPENAI_API_KEY."
        )
    if endpoint_required and not endpoint:
        raise RuntimeError(
            "No endpoint configured for --verifier openai_vision. "
            "Set GPT_54_ENDPOINT, AZURE_OPENAI_ENDPOINT, or OPENAI_ENDPOINT."
        )

    effective_model = requested_model_text or deployment
    if not effective_model:
        raise RuntimeError(
            "No model or deployment configured for --verifier openai_vision. "
            "Pass --model or set GPT_54_DEPLOYMENT / AZURE_OPENAI_DEPLOYMENT / OPENAI_DEPLOYMENT."
        )

    method_label = "openai_vision"
    if provider == "azure_openai":
        method_label = "azure_openai_vision"
    elif provider == "openai_compatible":
        method_label = "openai_compatible_vision"

    runtime.update(
        {
            "method_label": method_label,
            "requested_model": requested_model_text,
            "effective_model": effective_model,
            "provider": provider,
            "endpoint": endpoint,
            "api_key": api_key,
            "deployment": deployment,
            "endpoint_source": endpoint_source,
            "api_key_source": api_key_source,
            "deployment_source": deployment_source,
            "endpoint_required": endpoint_required,
            "vlm_ready": bool(resolved.get("vlm_ready")),
            "propagated": propagated,
        }
    )
    return runtime


def _openai_vision_verify(
    *,
    pdf_path: Path,
    cid: str,
    sid: str,
    topic: str | None,
    metric: str | None,
    candidate_pages: list[int],
    page_texts: list[str],
    verifier_runtime: dict[str, Any],
    model: str,
    page_dpi: int,
    max_verified_pages: int,
) -> tuple[list[int], list[dict[str, Any]]]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise RuntimeError("openai package is required for --verifier openai_vision") from exc

    client_kwargs: dict[str, Any] = {"api_key": verifier_runtime["api_key"]}
    if verifier_runtime.get("endpoint"):
        client_kwargs["base_url"] = verifier_runtime["endpoint"]

    client = OpenAI(**client_kwargs)
    scored_pages: list[dict[str, Any]] = []
    cache_dir = (
        settings.regcom_task1_vlm_cache_dir
        / _sanitize_cache_component(str(verifier_runtime.get("provider") or "openai"))
        / _sanitize_cache_component(model)
        / f"dpi{page_dpi}"
    )
    for page_number in candidate_pages:
        cache_file = cache_dir / (
            f"{_sanitize_cache_component(cid)}__{_sanitize_cache_component(sid)}__p{page_number:04d}.json"
        )
        if cache_file.exists():
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            _, image_base64 = _render_page_image(pdf_path, page_number, page_dpi)
            page_text = page_texts[page_number - 1] if 1 <= page_number <= len(page_texts) else ""
            prompt = (
                "You are verifying whether an ESG report page is relevant for a SASB metric. "
                "Return JSON with keys is_relevant (boolean), confidence (0-1), and reason (short string).\n\n"
                f"Topic: {topic or ''}\n"
                f"Metric: {metric or ''}\n"
                f"Page text excerpt: {page_text[:1200]}"
            )
            response = client.chat.completions.create(
                model=model,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
                        ],
                    }
                ],
                temperature=0,
                max_completion_tokens=200,
            )
            payload = json.loads(response.choices[0].message.content)
            payload["page"] = page_number
            payload["model"] = model
            payload["verifier_provider"] = verifier_runtime.get("provider")
            payload["verifier_deployment"] = verifier_runtime.get("deployment")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        scored_pages.append(
            {
                "page": page_number,
                "score": float(payload.get("confidence", 0.0) or 0.0),
                "decision": bool(payload.get("is_relevant")),
                "reason": payload.get("reason"),
                "excerpt": _normalize_text(page_texts[page_number - 1])[:280],
            }
        )

    scored_pages.sort(key=lambda item: (-item["score"], item["page"]))
    selected = [item for item in scored_pages if item["decision"]][:max_verified_pages]
    return [item["page"] for item in selected], scored_pages


def _score_prediction(predicted_pages: list[int], gold_pages: list[int]) -> dict[str, float | int]:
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


def _macro_average(metric_rows: list[dict[str, Any]]) -> dict[str, float]:
    if not metric_rows:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    return {
        "precision": sum(row["scores"]["precision"] for row in metric_rows) / len(metric_rows),
        "recall": sum(row["scores"]["recall"] for row in metric_rows) / len(metric_rows),
        "f1": sum(row["scores"]["f1"] for row in metric_rows) / len(metric_rows),
    }


def main() -> int:
    args = parse_args()
    verifier_runtime = _resolve_verifier_runtime(args.verifier, args.model)
    records = _load_manifest_records(args.split, args.language, manifest_path=args.manifest_path)
    grouped = _group_records_by_doc(records)
    selected_docs = _select_documents(grouped, args.cid, args.limit_docs)
    if not selected_docs:
        raise SystemExit("No matching documents found in manifest.")

    run_id = datetime.now(timezone.utc).strftime("task1_toc_%Y%m%dT%H%M%SZ")
    run_dir = args.output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "language": args.language,
        "manifest_path": str(args.manifest_path.resolve()) if args.manifest_path else None,
        "cids": args.cid,
        "limit_docs": args.limit_docs,
        "max_sections": args.max_sections,
        "max_pages_per_section": args.max_pages_per_section,
        "max_verified_pages": args.max_verified_pages,
        "verifier": args.verifier,
        "verifier_method": verifier_runtime["method_label"],
        "requested_model": verifier_runtime["requested_model"],
        "model": verifier_runtime["effective_model"],
        "page_dpi": args.page_dpi,
        "verifier_provider": verifier_runtime["provider"],
        "verifier_endpoint_alias": verifier_runtime["endpoint_source"],
        "verifier_api_key_alias": verifier_runtime["api_key_source"],
        "verifier_deployment": verifier_runtime["deployment"],
        "vlm_env_propagated": verifier_runtime["propagated"],
        "resolved_vlm_env": {
            "provider": verifier_runtime["provider"],
            "endpoint_source": verifier_runtime["endpoint_source"],
            "api_key_source": verifier_runtime["api_key_source"],
            "deployment_source": verifier_runtime["deployment_source"],
            "endpoint_required": verifier_runtime["endpoint_required"],
            "vlm_ready": verifier_runtime["vlm_ready"],
        },
    }
    (run_dir / "config.json").write_text(json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pipeline = ToCPipeline(
        locator_method="lexicon",
        extractor_method="regex_block",
        hierarchy_method="numeric_prefix",
        document_loader_method="fitz",
    )

    document_results: list[dict[str, Any]] = []
    all_metric_rows: list[dict[str, Any]] = []

    for doc_id, doc_records in selected_docs:
        first = doc_records[0]
        pdf_path = _resolve_path(first.get("pdf_path"))
        if pdf_path is None or not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found for {doc_id}: {first.get('pdf_path')}")

        page_texts = _load_page_texts(pdf_path)
        toc_error = None
        try:
            toc_entries = _normalize_toc_entries(pipeline.run(str(pdf_path)), total_pages=len(page_texts))
        except Exception as exc:
            toc_entries = []
            toc_error = f"{type(exc).__name__}: {exc}"
        metric_results: list[dict[str, Any]] = []
        for record in sorted(doc_records, key=lambda item: str(item.get("sid"))):
            candidate_sections = _score_toc_sections(
                record.get("topic"), record.get("metric"), toc_entries, args.max_sections
            )
            candidate_pages = _expand_candidate_pages(
                candidate_sections, len(page_texts), args.max_pages_per_section
            )
            locator_source = "toc"
            if not candidate_pages:
                candidate_pages = _fallback_candidate_pages(
                    record.get("topic"), record.get("metric"), page_texts, args.max_verified_pages
                )
                locator_source = "full_document_fallback"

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
                "predicted_pages": predicted_pages,
                "locator_source": locator_source,
                "verifier": args.verifier,
                "verifier_method": verifier_runtime["method_label"],
                "verifier_details": verifier_details,
                "scores": scores,
            }
            metric_results.append(metric_result)
            all_metric_rows.append(metric_result)

        document_results.append(
            {
                "doc_id": doc_id,
                "cid": first.get("cid"),
                "pdf_path": first.get("pdf_path"),
                "toc_entry_count": len(toc_entries),
                "toc_error": toc_error,
                "toc_entries": toc_entries,
                "metrics": metric_results,
                "summary": _macro_average(metric_results),
            }
        )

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