#!/usr/bin/env python3
"""Run a canonical RegCOM Task 1 Subtask 2 pipeline from normalized manifests.

Pipeline:
    manifest row -> page evidence resolution -> LLM/VLM classification -> run report

The runner reads canonical ``subtask2_{split}.jsonl`` manifests and produces
stable run artifacts under ``data/runs/regcom/task1/``. The reported system does
not use the manifest evidence excerpt as verifier input: it resolves full-page
text via PyMuPDF, can fall back to Azure Document Intelligence for sparse or
image-heavy pages, and can optionally send the rendered page image to a
multimodal verifier.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


_BOOTSTRAP_REPO_ROOT = Path(__file__).resolve().parents[2]
for _path in (_BOOTSTRAP_REPO_ROOT, _BOOTSTRAP_REPO_ROOT / "research/core/src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


from config.settings import settings

try:
    from dotenv import dotenv_values
except ImportError:
    dotenv_values = None

try:
    from openai import APIError, APITimeoutError, RateLimitError
except ImportError:
    APIError = Exception
    APITimeoutError = Exception
    RateLimitError = Exception

try:
    from _vlm_env import build_vlm_client
except ImportError:
    from scripts._vlm_env import build_vlm_client

try:
    from exemplar_retrieval import build_index, render_exemplars
except ImportError:
    from scripts.pipeline.exemplar_retrieval import build_index, render_exemplars


LANGUAGES = ("english", "chinese", "french", "japanese", "korean", "thai")
LANGUAGE_CHOICES = LANGUAGES + ("all",)
LABEL_ORDER = ("no", "yes but not complete", "yes")
TEXT_SOURCE_CHOICES = ("fitz_then_azure_di", "auto", "manifest_excerpt", "fitz", "azure_di")
VERIFIER_INPUT_CHOICES = ("text_only", "image_only", "text_plus_image")
PROMPT_VERSION = "v2_three_class_page_verification_no_excerpt_multimodal"
FEWSHOT_PROMPT_VERSION = "v3_three_class_page_verification_fewshot_tfidf_top3"
EXEMPLAR_CHOICES = ("none", "tfidf_top3")
DI_MODEL_ID = "prebuilt-layout"
MAX_RETRIES = 6
RETRY_BASE_DELAY_SECONDS = 2.0
_NO_TEMPERATURE_PREFIXES = ("gpt-5", "o1", "o3", "o4")
_RUNTIME_ENV_FILES = (
    settings.repo_root / ".env",
    settings.annotation_dir / ".env",
    settings.regcom_dir / ".env",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RegCOM Task 1 Subtask 2 from canonical manifests.")
    parser.add_argument("--split", choices=("train", "test"), default="test")
    parser.add_argument("--language", choices=LANGUAGE_CHOICES, default="english")
    parser.add_argument(
        "--manifest-path",
        type=Path,
        help="Optional explicit subtask2 manifest path. Overrides --split/--language manifest resolution.",
    )
    parser.add_argument(
        "--cid",
        action="append",
        default=[],
        help="Restrict to one or more company ids (repeatable).",
    )
    parser.add_argument(
        "--limit-records",
        type=int,
        default=0,
        help="Maximum manifest rows per language after filtering. 0 means all rows.",
    )
    parser.add_argument(
        "--page-text-source",
        choices=TEXT_SOURCE_CHOICES,
        default="fitz_then_azure_di",
        help="How page text should be resolved before classification. The default does not use manifest excerpts.",
    )
    parser.add_argument(
        "--verifier-input-mode",
        choices=VERIFIER_INPUT_CHOICES,
        default="text_only",
        help="Evidence supplied to the Subtask 2 verifier.",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=12000,
        help="Maximum page-text characters sent to the classifier.",
    )
    parser.add_argument(
        "--page-dpi",
        type=int,
        default=150,
        help="Render DPI for page images when using image-only or text-plus-image verification.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", ""),
        help="Optional model override for the OpenAI-compatible classifier.",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=220,
        help="Maximum completion tokens for the classifier response.",
    )
    parser.add_argument(
        "--sample-records",
        type=int,
        default=0,
        help="Seeded random sample of this many records per language (pilot runs). 0 disables sampling.",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=20260824,
        help="Seed for --sample-records, so a pilot sample is reproducible.",
    )
    parser.add_argument(
        "--exemplars",
        choices=EXEMPLAR_CHOICES,
        default="none",
        help=(
            "Few-shot exemplar conditioning for the verifier. 'none' reproduces the reported "
            "zero-shot system byte-for-byte, including its prompt version and response cache."
        ),
    )
    parser.add_argument(
        "--exemplar-k",
        type=int,
        default=3,
        help="Number of labelled training cases to include when --exemplars is not 'none'.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=settings.regcom_task1_runs_dir,
        help="Directory under which run artifacts will be written.",
    )
    return parser.parse_args()


def _load_runtime_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if dotenv_values is not None:
        for env_path in _RUNTIME_ENV_FILES:
            if not env_path.exists():
                continue
            for key, value in dotenv_values(env_path).items():
                if value is not None:
                    env[str(key)] = str(value)
    for key, value in os.environ.items():
        if value:
            env[key] = value
    return env


def _resolve_di_runtime_config(propagate: bool = True) -> dict[str, str | bool]:
    env = _load_runtime_env()
    endpoint = str(env.get("AZURE_DI_ENDPOINT", "") or "")
    api_key = str(env.get("AZURE_DI_KEY", "") or "")
    propagated = False
    if propagate:
        if endpoint and not os.environ.get("AZURE_DI_ENDPOINT"):
            os.environ["AZURE_DI_ENDPOINT"] = endpoint
            propagated = True
        if api_key and not os.environ.get("AZURE_DI_KEY"):
            os.environ["AZURE_DI_KEY"] = api_key
            propagated = True
    return {
        "endpoint": endpoint,
        "api_key": api_key,
        "propagated": propagated,
        "di_ready": bool(endpoint and api_key),
    }


def _build_di_client(di_runtime: dict[str, str | bool]) -> Any:
    endpoint = str(di_runtime.get("endpoint") or "")
    api_key = str(di_runtime.get("api_key") or "")
    if not endpoint or not api_key:
        raise RuntimeError("Azure DI is not configured. Set AZURE_DI_ENDPOINT and AZURE_DI_KEY.")

    try:
        from azure.ai.documentintelligence import DocumentIntelligenceClient
        from azure.core.credentials import AzureKeyCredential
    except ImportError as exc:
        raise RuntimeError(
            "azure-ai-documentintelligence is required for Azure DI-backed page text resolution"
        ) from exc

    return DocumentIntelligenceClient(endpoint=endpoint, credential=AzureKeyCredential(api_key))


def _resolve_path(path_text: str | None) -> Path | None:
    if not path_text:
        return None
    candidate = Path(path_text)
    if candidate.is_absolute():
        return candidate
    return settings.repo_root / candidate


def _sanitize_cache_component(text: str | None) -> str:
    normalized = re.sub(r"\s+", " ", str(text or "").strip().lower())
    compact = re.sub(r"[^a-z0-9._-]+", "_", normalized)
    return compact.strip("_") or "default"


def _path_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _normalize_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_manifest_records(split: str, language: str, manifest_path: Path | None = None) -> list[dict[str, Any]]:
    manifest_path = manifest_path or (settings.regcom_task1_by_language_manifests_dir / language / f"subtask2_{split}.jsonl")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    return _load_jsonl(manifest_path)


def _filter_records(
    records: list[dict[str, Any]],
    requested_cids: list[str],
    limit_records: int,
    sample_records: int = 0,
    sample_seed: int = 0,
) -> list[dict[str, Any]]:
    requested = {_normalize_text(cid) for cid in requested_cids if _normalize_text(cid)}
    filtered = [
        record
        for record in sorted(records, key=lambda item: (str(item.get("cid") or ""), str(item.get("id") or "")))
        if not requested or _normalize_text(record.get("cid")) in requested
    ]
    if sample_records > 0:
        # Seeded sample for pilots. --limit-records takes the head of a (cid, id)
        # sort, which would draw the whole pilot from the alphabetically first
        # documents of each language.
        sampler = random.Random(sample_seed)
        if sample_records < len(filtered):
            filtered = sampler.sample(filtered, sample_records)
        filtered = sorted(filtered, key=lambda item: str(item.get("id") or ""))
    if limit_records > 0:
        filtered = filtered[:limit_records]
    return filtered


def _language_display(language: str) -> str:
    mapping = {
        "english": "English",
        "chinese": "Chinese",
        "french": "French",
        "japanese": "Japanese",
        "korean": "Korean",
        "thai": "Thai",
    }
    return mapping.get(language, language.title())


def _build_system_prompt(language: str, verifier_input_mode: str) -> str:
    evidence_description = {
        "text_only": "the full text extracted from one page of an ESG report",
        "image_only": "a rendered image of one full page of an ESG report",
        "text_plus_image": "the full text and rendered image of one page of an ESG report",
    }.get(verifier_input_mode, "one page of an ESG report")
    return (
        f"The sustainability report page you are analysing is written in {_language_display(language)}.\n\n"
        "You are an expert ESG analyst evaluating corporate sustainability reports against SASB "
        "(Sustainability Accounting Standards Board) metrics.\n\n"
        f"Given a SASB metric and {evidence_description}, classify the "
        "relationship as exactly one of:\n"
        '- "yes"                   — The page directly addresses the metric AND satisfies the required '
        "category/unit of measurement.\n"
        '- "yes but not complete"  — The page addresses the metric topic but is missing or has an '
        "incorrect unit/category (partial disclosure).\n"
        '- "no"                    — The page does not address the metric at all.\n\n'
        "Respond ONLY with a JSON object in this exact format (no extra text):\n"
        '{"label": "<one of the three labels above>", "reasoning": "<one sentence>"}'
    )


def _build_user_prompt(
    record: dict[str, Any],
    page_text: str,
    max_chars: int,
    verifier_input_mode: str,
    exemplar_block: str = "",
) -> str:
    topic = _normalize_text(record.get("topic"))
    metric = _normalize_text(record.get("metric"))
    category = _normalize_text(record.get("category")) or "N/A"
    unit = _normalize_text(record.get("unit")) or "N/A"
    value = _normalize_text(record.get("value")) or "N/A"
    prompt = (
        f"SASB Topic:\n{topic or 'N/A'}\n\n"
        f"SASB Metric:\n{metric or 'N/A'}\n\n"
        f"Expected Category:\n{category}\n\n"
        f"Expected Unit:\n{unit}\n\n"
        f"Reference Value Field:\n{value}"
    )
    if verifier_input_mode in {"text_only", "text_plus_image"}:
        page_text_display = _truncate_text(page_text, max_chars) if page_text else "[No extracted page text was recovered.]"
        prompt += f"\n\nFull page text:\n{page_text_display}"
    if verifier_input_mode == "image_only":
        prompt += "\n\nUse the attached full-page image as the only page evidence."
    elif verifier_input_mode == "text_plus_image":
        prompt += "\n\nUse both the extracted text and the attached full-page image as page evidence."
    if exemplar_block:
        prompt += f"\n\n{exemplar_block}"
    return prompt


def _parse_label(raw_content: str) -> str | None:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError:
        return None
    label = _normalize_text(payload.get("label", "")).lower()
    if label in LABEL_ORDER:
        return label
    for valid_label in LABEL_ORDER:
        if valid_label in label:
            return valid_label
    return None


def _extract_reasoning(raw_content: str) -> str:
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError:
        return ""
    return _normalize_text(payload.get("reasoning", ""))


def _fitz_page_text(
    pdf_path: Path,
    page_number: int,
    document_cache: dict[str, fitz.Document],
    page_cache: dict[tuple[str, int], str],
) -> str:
    cache_key = (str(pdf_path), page_number)
    if cache_key in page_cache:
        return page_cache[cache_key]

    document = document_cache.get(str(pdf_path))
    if document is None:
        document = fitz.open(pdf_path)
        document_cache[str(pdf_path)] = document

    page_index = page_number - 1
    if page_index < 0 or page_index >= len(document):
        page_cache[cache_key] = ""
        return ""

    text = _normalize_text(document.load_page(page_index).get_text("text") or "")
    page_cache[cache_key] = text
    return text


def _pdf_identity(pdf_path: Path | None) -> str:
    if pdf_path is None or not pdf_path.exists():
        return "missing-pdf"
    stat = pdf_path.stat()
    return f"{pdf_path.resolve()}::{stat.st_size}::{stat.st_mtime_ns}"


def _pdf_identity_digest(pdf_path: Path | None) -> str:
    return hashlib.sha256(_pdf_identity(pdf_path).encode("utf-8")).hexdigest()[:16]


def _render_page_image(pdf_path: Path, page_number: int, page_dpi: int) -> tuple[Path, str]:
    image_dir = settings.regcom_task1_vlm_cache_dir / "subtask2_page_images" / _sanitize_cache_component(
        pdf_path.stem
    )
    image_dir.mkdir(parents=True, exist_ok=True)
    image_path = image_dir / f"page_{page_number:04d}_dpi{page_dpi}.png"
    if not image_path.exists():
        zoom = page_dpi / 72.0
        with fitz.open(pdf_path) as document:
            page_index = page_number - 1
            if page_index < 0 or page_index >= len(document):
                raise ValueError(f"Page {page_number} is outside PDF page range for {pdf_path}")
            page = document[page_index]
            pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            pixmap.save(str(image_path))
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return image_path, encoded


def _azure_di_page_text(
    *,
    di_client: Any,
    di_cache_dir: Path,
    language: str,
    cid: str,
    pdf_path: Path,
    page_number: int,
) -> str:
    cache_file = di_cache_dir / language / (
        f"{_sanitize_cache_component(cid)}__p{page_number:04d}.json"
    )
    if cache_file.exists():
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        return _normalize_text(payload.get("text", ""))

    with pdf_path.open("rb") as handle:
        pdf_bytes = handle.read()

    poller = di_client.begin_analyze_document(
        model_id=DI_MODEL_ID,
        body=pdf_bytes,
        content_type="application/octet-stream",
        pages=str(page_number),
    )
    result = poller.result()
    lines: list[str] = []
    for page in result.pages or []:
        for line in page.lines or []:
            lines.append(line.content)
    text = _normalize_text("\n".join(lines))

    payload = {
        "language": language,
        "cid": cid,
        "pdf_path": str(pdf_path),
        "page": page_number,
        "text": text,
        "model_id": DI_MODEL_ID,
    }
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return text


def _resolve_page_text(
    *,
    record: dict[str, Any],
    page_text_source: str,
    document_cache: dict[str, fitz.Document],
    fitz_page_cache: dict[tuple[str, int], str],
    di_client: Any | None,
    di_cache_dir: Path | None,
) -> tuple[str, str]:
    excerpt_text = _normalize_text(record.get("heading_or_fragment"))
    pdf_path = _resolve_path(record.get("pdf_path"))
    page_number = int(record.get("page") or 0)
    cid = str(record.get("cid") or "unknown-cid")
    language = str(record.get("language") or "unknown-language")

    if page_text_source == "manifest_excerpt" and excerpt_text:
        return excerpt_text, "manifest_excerpt"
    if page_text_source == "manifest_excerpt":
        return "", "manifest_excerpt_missing"

    if pdf_path is None or not pdf_path.exists() or page_number <= 0:
        return "", "missing_pdf_or_page"

    if page_text_source in {"fitz_then_azure_di", "auto", "fitz"}:
        fitz_text = _fitz_page_text(pdf_path, page_number, document_cache, fitz_page_cache)
        if fitz_text:
            return fitz_text, "fitz"
        if page_text_source == "fitz":
            return "", "fitz_empty"

    if page_text_source in {"fitz_then_azure_di", "auto", "azure_di"} and di_client is not None:
        di_text = _azure_di_page_text(
            di_client=di_client,
            di_cache_dir=di_cache_dir,
            language=language,
            cid=cid,
            pdf_path=pdf_path,
            page_number=page_number,
        )
        if di_text:
            return di_text, "azure_di"
        return "", "azure_di_empty"

    if page_text_source == "azure_di":
        return "", "azure_di_unavailable"
    if page_text_source in {"fitz_then_azure_di", "auto"}:
        return "", "fitz_empty_azure_di_unavailable"
    return "", "page_text_unresolved"


def _classify_record(
    *,
    client: Any,
    model: str,
    record: dict[str, Any],
    page_text: str,
    page_image_base64: str,
    page_image_path: Path | None,
    verifier_input_mode: str,
    page_text_source: str,
    page_dpi: int,
    max_chars: int,
    max_completion_tokens: int,
    llm_cache_dir: Path,
    exemplar_block: str = "",
    exemplar_digest: str = "",
    prompt_version: str = PROMPT_VERSION,
) -> tuple[str | None, str, str, dict[str, Any]]:
    pdf_path = _resolve_path(record.get("pdf_path"))
    page_number = int(record.get("page") or 0)
    language_cache_dir = llm_cache_dir / str(record.get("language") or "unknown-language")
    shared_cache_components = [
        _sanitize_cache_component(model),
        _sanitize_cache_component(prompt_version),
        _sanitize_cache_component(verifier_input_mode),
        _sanitize_cache_component(page_text_source),
        f"dpi{page_dpi}",
        _sanitize_cache_component(str(record.get("id") or "missing-id")),
    ]
    if exemplar_digest:
        # Keeps responses cached under one exemplar configuration from being
        # served for another (different k, strategy, or train pool).
        shared_cache_components.insert(2, f"ex{_sanitize_cache_component(exemplar_digest)}")
    page_component = f"p{page_number:04d}"
    cache_file = language_cache_dir / (
        "__".join(shared_cache_components + [f"pdf{_pdf_identity_digest(pdf_path)}", page_component]) + ".json"
    )
    legacy_cache_file = language_cache_dir / (
        "__".join(shared_cache_components + [_sanitize_cache_component(_pdf_identity(pdf_path)), page_component])
        + ".json"
    )

    for candidate_cache_file in (cache_file, legacy_cache_file):
        if not _path_exists(candidate_cache_file):
            continue
        payload = json.loads(candidate_cache_file.read_text(encoding="utf-8"))
        if candidate_cache_file != cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raw_content = str(payload.get("raw_response") or "")
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        return (
            payload.get("label"),
            raw_content,
            _normalize_text(payload.get("reasoning") or ""),
            {**usage, "cache": "hit"},
        )

    system_prompt = _build_system_prompt(str(record.get("language") or ""), verifier_input_mode)
    user_prompt = _build_user_prompt(record, page_text, max_chars, verifier_input_mode, exemplar_block)
    user_content: str | list[dict[str, Any]]
    if verifier_input_mode in {"image_only", "text_plus_image"}:
        if not page_image_base64:
            raise RuntimeError("Page image is required for image-based Subtask 2 verification")
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page_image_base64}"}},
        ]
    else:
        user_content = user_prompt
    call_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "response_format": {"type": "json_object"},
        "timeout": 30,
        "max_completion_tokens": max_completion_tokens,
    }
    if not any(model.lower().startswith(prefix) for prefix in _NO_TEMPERATURE_PREFIXES):
        call_kwargs["temperature"] = 0

    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(**call_kwargs)
            raw_content = str(response.choices[0].message.content or "")
            label = _parse_label(raw_content)
            reasoning = _extract_reasoning(raw_content)
            raw_usage = getattr(response, "usage", None)
            usage = {
                "prompt_tokens": getattr(raw_usage, "prompt_tokens", None),
                "completion_tokens": getattr(raw_usage, "completion_tokens", None),
                "total_tokens": getattr(raw_usage, "total_tokens", None),
            }
            payload = {
                "id": record.get("id"),
                "language": record.get("language"),
                "model": model,
                "prompt_version": prompt_version,
                "exemplar_digest": exemplar_digest or None,
                "verifier_input_mode": verifier_input_mode,
                "page_text_source": page_text_source,
                "page_dpi": page_dpi,
                "pdf_identity": _pdf_identity(pdf_path),
                "page_image_path": str(page_image_path) if page_image_path else None,
                "label": label,
                "reasoning": reasoning,
                "raw_response": raw_content,
                "usage": usage,
            }
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return label, raw_content, reasoning, {**usage, "cache": "miss"}
        except (RateLimitError, APIError, APITimeoutError) as exc:
            last_error = exc
            if attempt == MAX_RETRIES - 1:
                break
            time.sleep(RETRY_BASE_DELAY_SECONDS * (2**attempt))

    if last_error is not None:
        raise RuntimeError(f"Subtask 2 classification failed after {MAX_RETRIES} attempts") from last_error
    raise RuntimeError("Subtask 2 classification failed without an explicit exception")


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "records": 0,
            "documents": 0,
            "macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0},
            "weighted_f1": 0.0,
            "accuracy": 0.0,
            "per_label": {},
            "confusion_matrix": {"labels": list(LABEL_ORDER), "matrix": []},
            "label_distribution": {},
            "prediction_distribution": {},
            "page_text_sources": {},
            "verifier_input_modes": {},
            "missing_page_text_records": 0,
            "missing_page_image_records": 0,
            "failed_predictions": 0,
        }

    true_labels = [str(row["label"]) for row in rows]
    predicted_labels = [str(row["predicted_label"]) for row in rows]
    report = classification_report(
        true_labels,
        predicted_labels,
        labels=list(LABEL_ORDER),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(true_labels, predicted_labels, labels=list(LABEL_ORDER))

    return {
        "records": len(rows),
        "documents": len({str(row.get("doc_id") or "") for row in rows}),
        "macro": {
            "precision": float(report["macro avg"]["precision"]),
            "recall": float(report["macro avg"]["recall"]),
            "f1": float(report["macro avg"]["f1-score"]),
        },
        "weighted_f1": float(report["weighted avg"]["f1-score"]),
        "accuracy": float(accuracy_score(true_labels, predicted_labels)),
        "per_label": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            }
            for label in LABEL_ORDER
        },
        "confusion_matrix": {
            "labels": list(LABEL_ORDER),
            "matrix": [[int(value) for value in row] for row in matrix.tolist()],
        },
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


def _default_label_for_failed_record(page_text: str) -> str:
    return "no" if not page_text else "no"


def main() -> int:
    args = parse_args()
    client, model_runtime = build_vlm_client(args.model, propagate=True)
    di_runtime = _resolve_di_runtime_config(propagate=True)
    di_client = None
    text_required = args.verifier_input_mode in {"text_only", "text_plus_image"}
    image_required = args.verifier_input_mode in {"image_only", "text_plus_image"}
    if text_required and args.page_text_source in {"fitz_then_azure_di", "auto", "azure_di"}:
        di_client = _build_di_client(di_runtime) if bool(di_runtime.get("di_ready")) else None

    languages = LANGUAGES if args.language == "all" else (args.language,)

    document_cache: dict[str, fitz.Document] = {}
    fitz_page_cache: dict[tuple[str, int], str] = {}

    exemplar_index = None
    exemplar_digest = ""
    effective_prompt_version = PROMPT_VERSION
    if args.exemplars != "none":
        effective_prompt_version = FEWSHOT_PROMPT_VERSION

        def _train_page_text(record: dict[str, Any]) -> str:
            # PyMuPDF only: the Azure DI fallback is billed per page and must not
            # be reached while preparing the (free) retrieval memory.
            text, _ = _resolve_page_text(
                record=record,
                page_text_source="fitz",
                document_cache=document_cache,
                fitz_page_cache=fitz_page_cache,
                di_client=None,
                di_cache_dir=None,
            )
            return text

        train_pool: list[dict[str, Any]] = []
        for language in languages:
            train_pool.extend(_load_manifest_records("train", language))
        exemplar_index = build_index(train_pool, _train_page_text, k=args.exemplar_k)
        exemplar_digest = exemplar_index.config_digest()
        print(
            f"exemplar_index pool={len(exemplar_index.train_records)} k={args.exemplar_k} digest={exemplar_digest}",
            flush=True,
        )

    run_id = datetime.now(timezone.utc).strftime("task1_subtask2_%Y%m%dT%H%M%SZ")
    run_dir = args.output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_payload = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "language": args.language,
        "languages": list(languages),
        "manifest_path": str(args.manifest_path.resolve()) if args.manifest_path else None,
        "cids": args.cid,
        "limit_records": args.limit_records,
        "sample_records": args.sample_records,
        "sample_seed": args.sample_seed if args.sample_records else None,
        "page_text_source": args.page_text_source,
        "evidence_source_policy": "manifest_excerpt_only" if args.page_text_source == "manifest_excerpt" else "no_manifest_excerpt",
        "verifier_input_mode": args.verifier_input_mode,
        "max_chars": args.max_chars,
        "page_dpi": args.page_dpi,
        "max_completion_tokens": args.max_completion_tokens,
        "classifier_method": f"azure_openai_gpt54_page_classification_{args.verifier_input_mode}",
        "prompt_version": effective_prompt_version,
        "exemplars": args.exemplars,
        "exemplar_k": args.exemplar_k if args.exemplars != "none" else 0,
        "exemplar_digest": exemplar_digest or None,
        "requested_model": model_runtime["requested_model"],
        "model": model_runtime["effective_model"],
        "classifier_provider": model_runtime["provider"],
        "classifier_endpoint_alias": model_runtime["endpoint_source"],
        "classifier_api_key_alias": model_runtime["api_key_source"],
        "classifier_deployment": model_runtime["deployment"],
        "vlm_env_propagated": model_runtime["propagated"],
        "di_ready": bool(di_runtime.get("di_ready")),
        "di_env_propagated": bool(di_runtime.get("propagated")),
    }
    (run_dir / "config.json").write_text(json.dumps(config_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    llm_cache_dir = settings.regcom_task1_llm_cache_dir / "subtask2"
    di_cache_dir = settings.regcom_task1_azure_di_cache_dir / "subtask2"

    try:
        all_rows: list[dict[str, Any]] = []
        per_language_summary: dict[str, Any] = {}
        per_language_rows: dict[str, list[dict[str, Any]]] = {}

        for language in languages:
            manifest_rows = _load_manifest_records(args.split, language, manifest_path=args.manifest_path)
            selected_rows = _filter_records(
                manifest_rows, args.cid, args.limit_records, args.sample_records, args.sample_seed
            )
            print(
                f"language={language} selected_records={len(selected_rows)} verifier_input_mode={args.verifier_input_mode}",
                flush=True,
            )
            if not selected_rows:
                per_language_summary[language] = _summarize_rows([])
                per_language_rows[language] = []
                continue

            language_rows: list[dict[str, Any]] = []
            for record_index, record in enumerate(selected_rows, start=1):
                page_text, resolved_source = _resolve_page_text(
                    record=record,
                    page_text_source=args.page_text_source,
                    document_cache=document_cache,
                    fitz_page_cache=fitz_page_cache,
                    di_client=di_client,
                    di_cache_dir=di_cache_dir,
                ) if text_required else ("", "not_used_image_only")

                page_image_path: Path | None = None
                page_image_base64 = ""
                image_render_status = "not_required"
                if image_required:
                    pdf_path = _resolve_path(record.get("pdf_path"))
                    page_number = int(record.get("page") or 0)
                    try:
                        if pdf_path is None or not pdf_path.exists() or page_number <= 0:
                            raise FileNotFoundError(f"Missing PDF or page for record {record.get('id')}")
                        page_image_path, page_image_base64 = _render_page_image(pdf_path, page_number, args.page_dpi)
                        image_render_status = "ok"
                    except Exception as exc:
                        image_render_status = f"error:{type(exc).__name__}"

                exemplar_block = ""
                exemplars: list[Any] = []
                if exemplar_index is not None:
                    exemplars = exemplar_index.select(record, page_text)
                    exemplar_block = render_exemplars(exemplars)

                classifier_status = "ok"
                raw_response = ""
                reasoning = ""
                call_usage: dict[str, Any] = {}
                predicted_label: str | None = None
                evidence_available = bool(page_text) if args.verifier_input_mode == "text_only" else bool(page_image_base64)
                if args.verifier_input_mode == "text_plus_image":
                    evidence_available = bool(page_image_base64)
                if evidence_available:
                    try:
                        predicted_label, raw_response, reasoning, call_usage = _classify_record(
                            client=client,
                            model=str(model_runtime["effective_model"]),
                            record=record,
                            page_text=page_text,
                            page_image_base64=page_image_base64,
                            page_image_path=page_image_path,
                            verifier_input_mode=args.verifier_input_mode,
                            page_text_source=resolved_source,
                            page_dpi=args.page_dpi,
                            max_chars=args.max_chars,
                            max_completion_tokens=args.max_completion_tokens,
                            llm_cache_dir=llm_cache_dir,
                            exemplar_block=exemplar_block,
                            exemplar_digest=exemplar_digest,
                            prompt_version=effective_prompt_version,
                        )
                    except Exception as exc:
                        classifier_status = f"error:{type(exc).__name__}"
                        raw_response = str(exc)

                if predicted_label is None:
                    predicted_label = _default_label_for_failed_record(page_text)
                    if classifier_status == "ok":
                        classifier_status = "fallback_no_label"

                row = {
                    "id": record.get("id"),
                    "split": record.get("split"),
                    "language": language,
                    "doc_id": record.get("doc_id"),
                    "cid": record.get("cid"),
                    "sid": record.get("sid"),
                    "code": record.get("code"),
                    "page": record.get("page"),
                    "pdf_path": record.get("pdf_path"),
                    "topic": record.get("topic"),
                    "metric": record.get("metric"),
                    "category": record.get("category"),
                    "unit": record.get("unit"),
                    "value": record.get("value"),
                    "label": record.get("label"),
                    "predicted_label": predicted_label,
                    "correct": predicted_label == record.get("label"),
                    "verifier_input_mode": args.verifier_input_mode,
                    "evidence_source_policy": config_payload["evidence_source_policy"],
                    "page_text_source": resolved_source,
                    "page_text_chars": len(page_text),
                    "page_text_excerpt": _truncate_text(page_text, 500),
                    "page_image_path": str(page_image_path) if page_image_path else "",
                    "page_image_status": image_render_status,
                    "page_dpi": args.page_dpi,
                    "classifier_status": classifier_status,
                    "reasoning": reasoning,
                    "raw_response": raw_response,
                    "prompt_tokens": call_usage.get("prompt_tokens"),
                    "completion_tokens": call_usage.get("completion_tokens"),
                    "response_cache": call_usage.get("cache"),
                }
                if exemplar_index is not None:
                    row["exemplars"] = [exemplar.to_payload() for exemplar in exemplars]
                    # The official split reuses document identities, so an exemplar
                    # can come from the same report as the record being judged.
                    row["exemplar_same_document"] = any(exemplar.same_document for exemplar in exemplars)
                    row["exemplar_scopes"] = [exemplar.scope for exemplar in exemplars]
                language_rows.append(row)
                all_rows.append(row)
                if record_index == 1 or record_index % 25 == 0 or record_index == len(selected_rows):
                    print(
                        f"progress language={language} records={record_index}/{len(selected_rows)} "
                        f"latest_status={classifier_status} latest_source={resolved_source} image_status={image_render_status}",
                        flush=True,
                    )

            per_language_rows[language] = language_rows
            per_language_summary[language] = _summarize_rows(language_rows)
            language_macro = per_language_summary[language]["macro"]
            print(
                "completed language={language} records={records} macro_f1={f1:.3f} accuracy={accuracy:.3f}".format(
                    language=language,
                    records=per_language_summary[language]["records"],
                    f1=language_macro["f1"],
                    accuracy=per_language_summary[language]["accuracy"],
                ),
                flush=True,
            )

        overall_summary = _summarize_rows(all_rows)
        summary_payload = {
            "run_id": run_id,
            "split": args.split,
            "language": args.language,
            "languages": list(languages),
            "records": overall_summary["records"],
            "documents": overall_summary["documents"],
            "macro": overall_summary["macro"],
            "weighted_f1": overall_summary["weighted_f1"],
            "accuracy": overall_summary["accuracy"],
            "page_text_sources": overall_summary["page_text_sources"],
            "verifier_input_modes": overall_summary["verifier_input_modes"],
            "missing_page_text_records": overall_summary["missing_page_text_records"],
            "missing_page_image_records": overall_summary["missing_page_image_records"],
            "failed_predictions": overall_summary["failed_predictions"],
            "per_language": per_language_summary,
            "confusion_matrix": overall_summary["confusion_matrix"],
        }
        results_payload = {
            "config": config_payload,
            "summary": summary_payload,
            "records": all_rows,
            "records_by_language": per_language_rows,
        }

        (run_dir / "results.json").write_text(
            json.dumps(results_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (run_dir / "summary.json").write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        print(f"run_dir={run_dir}")
        print(f"records={summary_payload['records']} documents={summary_payload['documents']}")
        print(
            "macro_precision={precision:.3f} macro_recall={recall:.3f} macro_f1={f1:.3f} accuracy={accuracy:.3f}".format(
                precision=summary_payload["macro"]["precision"],
                recall=summary_payload["macro"]["recall"],
                f1=summary_payload["macro"]["f1"],
                accuracy=summary_payload["accuracy"],
            )
        )
        return 0
    finally:
        for document in document_cache.values():
            document.close()


if __name__ == "__main__":
    raise SystemExit(main())