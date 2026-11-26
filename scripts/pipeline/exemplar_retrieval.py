#!/usr/bin/env python3
"""Label-balanced, same-metric-first exemplar retrieval for the Subtask 2 verifier.

Mirrors the retrieval-memory design reported by team IMNTPU (SASBPageRAG) so that
our few-shot rows are comparable to theirs: the labelled train split is used as a
retrieval memory, TF-IDF selects similar cases, and the selected set is balanced
across the three labels with same-metric examples preferred.

No model calls. Train-side page text must be resolved with PyMuPDF only — the
Azure Document Intelligence fallback is billed per page, so letting exemplar
preparation reach it would turn a $0 step into a paid one.

Selection, in order, for each label in (yes, yes but not complete, no):
  1. same SASB metric code, 2. same topic, 3. global pool
taking the highest-similarity train row not already chosen. If fewer than ``k``
rows are found this way, the remaining slots are filled by similarity alone.

Exclusion rule (pre-registered): a train row sharing
``(language, cid, sid, page)`` with the query is never used as an exemplar — the
official split reuses document identities, and exactly one record is present in
both splits with the same gold label, which would otherwise hand the verifier its
own answer.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LABEL_ORDER = ("yes", "yes but not complete", "no")
DEFAULT_K = 3
DEFAULT_SNIPPET_CHARS = 1200
STRATEGY = "tfidf_label_balanced_same_metric_first"
TFIDF_PARAMS: dict[str, Any] = {"ngram_range": (1, 2), "sublinear_tf": True, "min_df": 1}


def _normalize(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + " [...]"


def _record_key(record: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(record.get("language") or ""),
        str(record.get("cid") or ""),
        str(record.get("sid") or ""),
        str(record.get("page") or ""),
    )


def _retrieval_document(record: dict[str, Any], page_text: str) -> str:
    """The text a record is indexed and queried by (metadata plus page evidence)."""
    parts = [
        _normalize(record.get("topic")),
        _normalize(record.get("metric")),
        _normalize(record.get("code")),
        _normalize(record.get("category")),
        _normalize(record.get("unit")),
        _normalize(page_text),
    ]
    return " \n ".join(part for part in parts if part)


@dataclass(frozen=True)
class Exemplar:
    """One selected training case, ready to be rendered into a prompt."""

    train_id: str
    label: str
    topic: str
    metric: str
    code: str
    category: str
    unit: str
    evidence: str
    similarity: float
    scope: str
    same_document: bool

    def to_payload(self) -> dict[str, Any]:
        return {
            "train_id": self.train_id,
            "label": self.label,
            "code": self.code,
            "similarity": round(self.similarity, 6),
            "scope": self.scope,
            "same_document": self.same_document,
        }


@dataclass
class ExemplarIndex:
    """TF-IDF retrieval memory over the labelled Subtask 2 train split."""

    train_records: Sequence[dict[str, Any]]
    train_texts: Sequence[str]
    k: int = DEFAULT_K
    snippet_chars: int = DEFAULT_SNIPPET_CHARS
    _vectorizer: TfidfVectorizer = field(init=False, repr=False)
    _matrix: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.train_records) != len(self.train_texts):
            raise ValueError("train_records and train_texts must be the same length")
        if not self.train_records:
            raise ValueError("exemplar index requires a non-empty train pool")
        self._vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
        self._matrix = self._vectorizer.fit_transform(self.train_texts)

    # ---- provenance -----------------------------------------------------

    def config_digest(self) -> str:
        """Stable digest of everything that changes what an exemplar set is.

        Enters the LLM cache key alongside the prompt version so that changing
        ``k``, the strategy, or the train pool cannot silently collide with
        responses cached under a different configuration.
        """
        pool = [
            f"{record.get('id')}|{record.get('label')}"
            for record in self.train_records
        ]
        payload = json.dumps(
            {
                "strategy": STRATEGY,
                "k": self.k,
                "snippet_chars": self.snippet_chars,
                "tfidf": {key: list(value) if isinstance(value, tuple) else value for key, value in TFIDF_PARAMS.items()},
                "pool": sorted(pool),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    # ---- selection ------------------------------------------------------

    def select(self, record: dict[str, Any], page_text: str) -> list[Exemplar]:
        query = _retrieval_document(record, page_text)
        if not query.strip():
            return []
        similarities = cosine_similarity(self._vectorizer.transform([query]), self._matrix)[0]

        query_key = _record_key(record)
        query_cid = str(record.get("cid") or "")
        query_language = str(record.get("language") or "")
        query_code = _normalize(record.get("code")).lower()
        query_topic = _normalize(record.get("topic")).lower()

        eligible = [
            index
            for index in range(len(self.train_records))
            if _record_key(self.train_records[index]) != query_key
        ]
        by_similarity = sorted(eligible, key=lambda index: float(similarities[index]), reverse=True)

        def scope_of(index: int) -> str:
            train = self.train_records[index]
            if query_code and _normalize(train.get("code")).lower() == query_code:
                return "same_metric"
            if query_topic and _normalize(train.get("topic")).lower() == query_topic:
                return "same_topic"
            return "global"

        chosen: list[int] = []
        for label in LABEL_ORDER:
            if len(chosen) >= self.k:
                break
            for scope in ("same_metric", "same_topic", "global"):
                pick = next(
                    (
                        index
                        for index in by_similarity
                        if index not in chosen
                        and _normalize(self.train_records[index].get("label")).lower() == label
                        and scope_of(index) == scope
                    ),
                    None,
                )
                if pick is not None:
                    chosen.append(pick)
                    break

        for index in by_similarity:
            if len(chosen) >= self.k:
                break
            if index not in chosen:
                chosen.append(index)

        return [
            self._to_exemplar(index, float(similarities[index]), scope_of(index), query_cid, query_language)
            for index in chosen[: self.k]
        ]

    def _to_exemplar(self, index: int, similarity: float, scope: str, query_cid: str, query_language: str) -> Exemplar:
        train = self.train_records[index]
        evidence = self.train_texts[index]
        return Exemplar(
            train_id=str(train.get("id") or ""),
            label=_normalize(train.get("label")).lower(),
            topic=_normalize(train.get("topic")),
            metric=_normalize(train.get("metric")),
            code=_normalize(train.get("code")),
            category=_normalize(train.get("category")) or "N/A",
            unit=_normalize(train.get("unit")) or "N/A",
            evidence=_truncate(_normalize(evidence), self.snippet_chars),
            similarity=similarity,
            scope=scope,
            same_document=(
                str(train.get("language") or "") == query_language and str(train.get("cid") or "") == query_cid
            ),
        )


def build_index(
    train_records: Iterable[dict[str, Any]],
    page_text_fn: Callable[[dict[str, Any]], str],
    *,
    k: int = DEFAULT_K,
    snippet_chars: int = DEFAULT_SNIPPET_CHARS,
) -> ExemplarIndex:
    """Build the retrieval memory, resolving each train row's page evidence.

    ``page_text_fn`` must resolve page text with PyMuPDF only (no billed
    fallback). Rows whose evidence cannot be recovered fall back to the
    manifest's ``heading_or_fragment`` so the label stays usable as an exemplar.
    """
    records: list[dict[str, Any]] = []
    texts: list[str] = []
    for record in train_records:
        if not _normalize(record.get("label")):
            continue
        page_text = _normalize(page_text_fn(record)) or _normalize(record.get("heading_or_fragment"))
        if not page_text:
            continue
        records.append(record)
        texts.append(_retrieval_document(record, page_text))
    return ExemplarIndex(train_records=records, train_texts=texts, k=k, snippet_chars=snippet_chars)


def render_exemplars(exemplars: Sequence[Exemplar]) -> str:
    """Render selected exemplars as the labelled-cases block of the user prompt."""
    if not exemplars:
        return ""
    blocks = []
    for position, exemplar in enumerate(exemplars, start=1):
        blocks.append(
            f"Example {position}\n"
            f"SASB Metric: {exemplar.metric or 'N/A'}\n"
            f"Expected Category: {exemplar.category}\n"
            f"Expected Unit: {exemplar.unit}\n"
            f"Page evidence: {exemplar.evidence}\n"
            f"Correct label: {exemplar.label}"
        )
    return (
        "Labelled examples from the training set, for calibration only. "
        "They are different pages from the one you must judge.\n\n" + "\n\n".join(blocks)
    )
