"""Shared data models and utilities for the ToC extraction pipeline.

Contains:
- ToCPage  : hand-off object between Locator → Extractor → HierarchyBuilder
- ToCEntry : a single parsed ToC row (title + page number)
- parse_page_label : classifies raw page labels into (scheme, ordinal)
- Exception hierarchy for page-offset errors
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import re

from ..models import DocumentNode


# ---------------------------------------------------------------------------
# Page-numbering scheme constants
# ---------------------------------------------------------------------------

# Recognised page-numbering schemes.
# arabic : standard decimal integers  (1, 2, 3 …)
# roman  : lower-case Roman numerals  (i, ii, iii, iv …)
# alpha-X: appendix alpha prefix X    (A-1, A-2 … B-1, B-2 …)
PAGE_SCHEMES = ("arabic", "roman", "alpha")

# Roman numeral lookup (values 1–39 cover almost all practical preface lengths)
_ROMAN_VALUES: Dict[str, int] = {
    "i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5,
    "vi": 6, "vii": 7, "viii": 8, "ix": 9, "x": 10,
    "xi": 11, "xii": 12, "xiii": 13, "xiv": 14, "xv": 15,
    "xvi": 16, "xvii": 17, "xviii": 18, "xix": 19, "xx": 20,
    "xxi": 21, "xxii": 22, "xxiii": 23, "xxiv": 24, "xxv": 25,
    "xxvi": 26, "xxvii": 27, "xxviii": 28, "xxix": 29, "xxx": 30,
    "xxxi": 31, "xxxii": 32, "xxxiii": 33, "xxxiv": 34, "xxxv": 35,
    "xxxvi": 36, "xxxvii": 37, "xxxviii": 38, "xxxix": 39,
}


def parse_page_label(text: str) -> Optional[Tuple[str, int]]:
    """Classify a raw page-number label and return ``(scheme, ordinal)``.

    Schemes
    -------
    * ``"arabic"``  – plain decimal integer, e.g. ``"21"``
    * ``"roman"``   – lower-case Roman numeral, e.g. ``"iv"``
    * ``"alpha-A"`` – appendix label with letter prefix, e.g. ``"A-3"``
                      (the letter after ``"alpha-"`` identifies the appendix)

    Returns ``None`` when the label is not recognisable (caller should warn).

    Note: Roman numeral classification requires contextual confirmation from
    surrounding PAGE_NUMBER nodes (see ``build_physical_to_logical_map`` in
    ``toc_page_resolver``). This function marks candidate labels as ``"roman"``;
    the map builder demotes them to arabic when they are isolated.
    """
    t = text.strip().lower()

    # Arabic: plain integer
    if t.isdigit():
        return ("arabic", int(t))

    # Alphanumeric appendix: letter-hyphen-integer, e.g. "A-3", "B-12"
    alpha_match = re.fullmatch(r'([a-z])-([0-9]+)', t)
    if alpha_match:
        prefix = alpha_match.group(1).upper()
        ordinal = int(alpha_match.group(2))
        return (f"alpha-{prefix}", ordinal)

    # Roman numeral candidate
    if t in _ROMAN_VALUES:
        return ("roman", _ROMAN_VALUES[t])

    return None


# ---------------------------------------------------------------------------
# Exception hierarchy for page-offset errors
# ---------------------------------------------------------------------------

class PageOffsetError(Exception):
    """Base class for page-offset detection errors."""


class PageNumberNodesNotFoundError(PageOffsetError):
    """Raised when no PAGE_NUMBER nodes are found after the TOC.

    The caller should set ``doc_graph.page_offset`` manually before retrying.

    Example::

        doc_graph.page_offset = 2  # cover + blank page before logical page 1
        pipeline.run(pdf_path, doc_graph)
    """


class PageOffsetMismatchError(PageOffsetError):
    """Raised when PAGE_NUMBER nodes near the end of the document do not
    confirm the offset derived from the first post-TOC page number node.

    The caller should inspect the PDF and set ``doc_graph.page_offset`` manually.

    Example::

        doc_graph.page_offset = 3  # set after manual inspection
        pipeline.run(pdf_path, doc_graph)
    """


class PageGapAmbiguityError(PageOffsetError):
    """Raised when there are more physical pages between two anchors than the
    logical gap can accommodate (1-to-1 interpolation is impossible).

    Example: logical pages jump from 20 → 25 (gap=5) but 10 physical pages lie
    between the two PAGE_NUMBER anchors — it is impossible to decide which 5
    physical pages map to which of 20..25.

    Inspect the PDF at the indicated range and either:
    - Insert manual PAGE_NUMBER metadata for the intermediate pages, or
    - Set ``doc_graph.page_offset`` to use the legacy single-offset fallback.
    """


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ToCPage:
    """Hand-off object produced by a document-loader adapter and consumed by
    all ``toc_*`` pipeline steps.

    Attributes
    ----------
    page_idx:
        0-based physical page index within the PDF.
    page_node:
        DocumentNode of type PAGE with TEXT_BLOCK / PARAGRAPH children
        populated by the ingestion adapter (fitz or Azure DI).
        BoundingBox coordinates are **normalised** to [0, 1].
    fitz_page:
        Raw ``fitz.Page`` instance.  Set only by :func:`~lsr.document_loader.load_from_fitz`;
        ``None`` for ADI-sourced pages.  Kept for backward compatibility —
        prefer ``page_image`` for image-based methods.
    page_image:
        Pre-rendered PNG bytes of the page (resolution controlled by the
        loader's *render_dpi* parameter).  Set when the loader was called with
        ``render_images=True``, or populated lazily by methods that need it.
        ``None`` means the image has not been rendered yet.
    """
    page_idx: int
    page_node: DocumentNode
    fitz_page: Any = field(default=None, repr=False)
    page_image: Any = field(default=None, repr=False)  # Optional[bytes]


@dataclass
class ToCEntry:
    """A single entry in the table of contents."""
    title: str
    page_number: Optional[int] = None   # ordinal within the scheme; None = group header
    page_label: str = ""                # raw label as it appears in the TOC (e.g. "iv", "A-3")
    page_scheme: str = "arabic"         # one of PAGE_SCHEMES / "alpha-X"
    level: int = 1                      # indentation level (1=chapter, 2=section, …)
    section_number: str = ""
    confidence: float = 1.0
    section_number_bbox: Optional[Dict[str, float]] = None
    title_bbox: Optional[Dict[str, float]] = None
    page_label_bbox: Optional[Dict[str, float]] = None
    page_number_bbox: Optional[Dict[str, float]] = None
    pdf_page_start: Optional[int] = None   # physical 0-based PDF page index
    pdf_page_end: Optional[int] = None     # physical 0-based PDF page index (inclusive)

    """
    Example:
    ToCEntry(
        title="2.3 Risk Management",
        page_number=45,          # logical page number printed in the ToC
        page_label="45",         # raw label as it appears (e.g. "iv", "A-3", "45")
        page_scheme="arabic",    # "arabic" | "roman" | "alpha-X"
        level=2,                 # 1=chapter, 2=section, 3=subsection
        section_number="2.3",
        confidence=0.95,
        pdf_page_start=47,       # physical 0-based PDF page index
        pdf_page_end=51,         # physical 0-based PDF page index (inclusive)
    )

    Group header (no page number):
    ToCEntry(title="Appendices", page_number=None, level=1)
    """