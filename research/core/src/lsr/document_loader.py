"""Document loading adapters — engine-agnostic ingestion layer.

Converts PDF pages (or pre-extracted OCR results) into a uniform list of
:class:`~lsr.hierarchy.toc_models.ToCPage` objects that all ``toc_*`` modules
consume.  The ``toc_*`` scripts themselves never open PDFs or call OCR engines
directly; this module is the single boundary point.

Supported engines
-----------------
fitz (pymupdf)
    Digital PDFs with an embedded text layer.  Fast, zero API cost, provides
    font size + bold/italic flags.  Use for digitally-produced PDFs.
Azure Document Intelligence (ADI)
    Both digital and scanned PDFs.  Provides semantic role labels
    (``"pageNumber"``, ``"sectionHeading"``, …) and per-word confidence.
    Does **not** provide font size or bold/italic flags.

Both adapters normalise bounding boxes to [0, 1] using the page dimensions,
and map engine-specific concepts to the same :class:`~lsr.models.DocumentNode`
/ :class:`~lsr.models.BoundingBox` / :class:`~lsr.models.TextStyle` format.

Usage
-----
>>> from lsr.document_loader import load_from_fitz, load_from_azure_di
>>> pages = load_from_fitz("path/to/document.pdf", render_images=False)
>>> pages_adi = load_from_azure_di(adi_result_dict, pdf_path="path/to/document.pdf")
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

from .models import BoundingBox, DocumentNode, NodeType, TextStyle
from .hierarchy.toc_models import ToCPage


# ---------------------------------------------------------------------------
# Azure DI role → NodeType mapping
# ---------------------------------------------------------------------------

_ADI_ROLE_TO_NODE_TYPE: Dict[str, NodeType] = {
    "pageHeader":       NodeType.PAGE_HEADER,
    "pageFooter":       NodeType.PAGE_FOOTER,
    "pageNumber":       NodeType.PAGE_NUMBER,
    "title":            NodeType.TITLE,
    "sectionHeading":   NodeType.SECTION_HEADER,
    "footnote":         NodeType.FOOTNOTE,
    "formulaBlock":     NodeType.TEXT_BLOCK,
}


# ---------------------------------------------------------------------------
# Public adapter — fitz (pymupdf)
# ---------------------------------------------------------------------------

def load_from_fitz(
    pdf_path: str,
    max_pages: Optional[int] = None,
    render_images: bool = False,
    render_dpi: int = 150,
) -> List[ToCPage]:
    """Load document pages from a PDF using pymupdf (fitz).

    Reads the embedded text layer of the PDF — this is **not** OCR.  For
    digitally-produced PDFs (Word → PDF, LaTeX → PDF) the output is exact.
    Scanned PDFs with no embedded text will return pages with empty
    ``DocumentNode.children``.

    Parameters
    ----------
    pdf_path:
        Absolute or relative path to the PDF file.
    max_pages:
        If set, only the first *max_pages* pages are loaded.
    render_images:
        When ``True``, each page is also rendered to a PNG at *render_dpi* and
        stored as ``ToCPage.page_image`` (``bytes``).  Required when any
        downstream step uses a VLM or image-based LLM method.
    render_dpi:
        Resolution for page image rendering (only used when
        ``render_images=True``).

    Returns
    -------
    List[ToCPage]
        One :class:`~lsr.hierarchy.toc_models.ToCPage` per PDF page.
        ``ToCPage.fitz_page`` is set to the live ``fitz.Page`` object so that
        callers can render images on demand if needed.

    Raises
    ------
    ImportError
        When pymupdf is not installed.
    """
    try:
        import fitz  # pymupdf  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "pymupdf is required for load_from_fitz. "
            "Install with: pip install pymupdf"
        ) from exc

    doc = fitz.open(pdf_path)
    try:
        limit = min(max_pages, len(doc)) if max_pages is not None else len(doc)
        pages: List[ToCPage] = []

        for page_idx in range(limit):
            fitz_page = doc[page_idx]
            page_node = _fitz_page_to_node(fitz_page, page_idx)

            page_image: Optional[bytes] = None
            if render_images:
                pixmap = fitz_page.get_pixmap(dpi=render_dpi)
                page_image = pixmap.tobytes("png")

            pages.append(ToCPage(
                page_idx=page_idx,
                page_node=page_node,
                fitz_page=fitz_page,
                page_image=page_image,
            ))

        return pages
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Public adapter — Azure Document Intelligence
# ---------------------------------------------------------------------------

def load_from_azure_di(
    result: Dict[str, Any],
    pdf_path: Optional[str] = None,
    render_images: bool = False,
    render_dpi: int = 150,
) -> List[ToCPage]:
    """Load document pages from an Azure Document Intelligence result dict.

    The *result* dict should be the JSON-serialised
    ``AnalyzeResult`` object returned by the ADI ``begin_analyze_document``
    operation (pass ``result.as_dict()`` or ``json.loads(result_json)``).

    Azure DI provides semantic role labels and per-word confidence, but does
    **not** provide font size or bold/italic flags.  Those fields are set to
    ``None`` / ``False`` in the returned :class:`~lsr.models.TextStyle`.

    Parameters
    ----------
    result:
        Parsed ``AnalyzeResult`` as a plain Python dict.
    pdf_path:
        Path to the original PDF.  Required only when ``render_images=True``
        (pymupdf is used solely for rendering; no text is extracted from it).
    render_images:
        When ``True``, render each page to a PNG and store as
        ``ToCPage.page_image``.  Requires *pdf_path* and pymupdf.
    render_dpi:
        Resolution for rendering (only used when ``render_images=True``).

    Returns
    -------
    List[ToCPage]
        One :class:`~lsr.hierarchy.toc_models.ToCPage` per page reported by
        ADI.  ``ToCPage.fitz_page`` is always ``None``; use
        ``ToCPage.page_image`` for image-based methods.

    Raises
    ------
    ValueError
        When ``render_images=True`` but *pdf_path* is not provided.
    """
    if render_images and pdf_path is None:
        raise ValueError(
            "pdf_path is required when render_images=True so that pages can be "
            "rendered with pymupdf."
        )

    # Pre-render images if requested
    rendered: Dict[int, bytes] = {}
    if render_images:
        _fitz_render_all(pdf_path, render_dpi, rendered)  # type: ignore[arg-type]

    adi_pages = result.get("pages", [])
    pages: List[ToCPage] = []

    for adi_page in adi_pages:
        # ADI page indices are 1-based; convert to 0-based
        page_idx = int(adi_page.get("pageNumber", 1)) - 1
        adi_lines = adi_page.get("lines", [])
        page_w = float(adi_page.get("width", 1.0)) or 1.0
        page_h = float(adi_page.get("height", 1.0)) or 1.0

        page_node = DocumentNode(
            node_id=f"page_{page_idx}",
            node_type=NodeType.PAGE,
            text="",
            bbox=BoundingBox(x=0.0, y=0.0, width=1.0, height=1.0, page=page_idx),
        )

        # Collect paragraphs from the top-level paragraphs array, filtered to
        # this page by bounding region
        paragraphs = result.get("paragraphs", [])
        for p_idx, para in enumerate(paragraphs):
            # Each paragraph may span multiple bounding regions; take the first
            # that matches this page
            regions = para.get("boundingRegions", [])
            para_region = next(
                (r for r in regions if int(r.get("pageNumber", 0)) - 1 == page_idx),
                None,
            )
            if para_region is None:
                continue

            polygon = para_region.get("polygon", [])
            bbox = _polygon_to_bbox(polygon, page_w, page_h, page_idx)

            content = _paragraph_text_from_lines(para, adi_lines)
            if not content:
                content = para.get("content", "").strip()
            if not content:
                continue

            role = para.get("role", "")
            node_type = _ADI_ROLE_TO_NODE_TYPE.get(role, NodeType.PARAGRAPH)

            # Per-word confidence: average over words that intersect this paragraph
            confidence = _para_confidence(para, result.get("words", []), page_idx)

            child = DocumentNode(
                node_id=f"page_{page_idx}_para_{p_idx}",
                node_type=node_type,
                text=content,
                bbox=bbox,
                # ADI does not expose font metrics — leave as None/False
                style=TextStyle(
                    font_family=None,
                    font_size=None,
                    is_bold=False,
                    is_italic=False,
                ),
                confidence=confidence,
            )
            page_node.add_child(child)

        pages.append(ToCPage(
            page_idx=page_idx,
            page_node=page_node,
            fitz_page=None,
            page_image=rendered.get(page_idx),
        ))

    return pages


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _polygon_to_bbox(
    polygon: List[float],
    page_w: float,
    page_h: float,
    page_idx: int,
) -> BoundingBox:
    """Convert an ADI polygon (flat list of x,y pairs) to a normalised BoundingBox.

    ADI bounding polygons are a flat list of coordinates:
    ``[x0, y0, x1, y1, x2, y2, x3, y3]`` for a quadrilateral.  The coordinates
    are in the unit system of the page (inches or points — the page
    ``width``/``height`` fields use the same unit).

    This function computes the axis-aligned bounding box (AABB) by taking
    ``min``/``max`` of the x and y values, then normalises to [0, 1].

    Parameters
    ----------
    polygon:
        Flat list of coordinate pairs ``[x0, y0, x1, y1, …]``.  Must contain
        at least 4 values (one point).  An empty list returns a zero-size box.
    page_w:
        Page width in the same unit as the polygon coordinates.
    page_h:
        Page height in the same unit as the polygon coordinates.
    page_idx:
        0-based page index stored in the returned :class:`~lsr.models.BoundingBox`.

    Returns
    -------
    BoundingBox
        Normalised to [0, 1].
    """
    if not polygon or len(polygon) < 4:
        return BoundingBox(x=0.0, y=0.0, width=0.0, height=0.0, page=page_idx)

    xs = polygon[0::2]
    ys = polygon[1::2]

    x1, y1 = min(xs), min(ys)
    x2, y2 = max(xs), max(ys)

    pw = page_w if page_w > 0 else 1.0
    ph = page_h if page_h > 0 else 1.0

    return BoundingBox(
        x=x1 / pw,
        y=y1 / ph,
        width=(x2 - x1) / pw,
        height=(y2 - y1) / ph,
        page=page_idx,
    )


def _fitz_page_to_node(fitz_page: Any, page_idx: int) -> DocumentNode:
    """Convert a ``fitz.Page`` to a PAGE DocumentNode with TEXT_BLOCK children.

    Bounding boxes are **normalised** to [0, 1] using the page dimensions.
    This is the same conversion previously embedded inside ``ToCLocator``
    (now centralised here).
    """
    pw = fitz_page.rect.width or 1.0
    ph = fitz_page.rect.height or 1.0

    page_node = DocumentNode(
        node_id=f"page_{page_idx}",
        node_type=NodeType.PAGE,
        text="",
        bbox=BoundingBox(x=0.0, y=0.0, width=1.0, height=1.0, page=page_idx),
    )

    raw = fitz_page.get_text("dict")
    for b_idx, block in enumerate(raw.get("blocks", [])):
        if block.get("type") != 0:
            continue
        lines = block.get("lines", [])
        block_text = "\n".join(
            "".join(span["text"] for span in line.get("spans", []))
            for line in lines
        ).strip()
        if not block_text:
            continue

        first_span = (
            lines[0]["spans"][0]
            if lines and lines[0].get("spans")
            else {}
        )
        bx1, by1, bx2, by2 = block["bbox"]
        child = DocumentNode(
            node_id=f"page_{page_idx}_block_{b_idx}",
            node_type=NodeType.TEXT_BLOCK,
            text=block_text,
            bbox=BoundingBox(
                x=bx1 / pw,
                y=by1 / ph,
                width=(bx2 - bx1) / pw,
                height=(by2 - by1) / ph,
                page=page_idx,
            ),
            style=TextStyle(
                font_size=first_span.get("size"),
                is_bold=bool(first_span.get("flags", 0) & (1 << 4)),
            ),
        )
        page_node.add_child(child)

    return page_node


def _fitz_render_all(pdf_path: str, dpi: int, out: Dict[int, bytes]) -> None:
    """Render all pages of *pdf_path* to PNG bytes and store in *out*."""
    try:
        import fitz  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "pymupdf is required when render_images=True. "
            "Install with: pip install pymupdf"
        ) from exc
    doc = fitz.open(pdf_path)
    try:
        for page_idx in range(len(doc)):
            pixmap = doc[page_idx].get_pixmap(dpi=dpi)
            out[page_idx] = pixmap.tobytes("png")
    finally:
        doc.close()


def _span_range(span: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    """Return half-open [start, end) range for an ADI span."""
    try:
        start = int(span.get("offset"))
        length = int(span.get("length"))
    except (TypeError, ValueError):
        return None
    if start < 0 or length <= 0:
        return None
    return (start, start + length)


def _spans_overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    """Return True when half-open ranges [a0,a1) and [b0,b1) overlap."""
    return a[0] < b[1] and b[0] < a[1]


def _paragraph_text_from_lines(
    para: Dict[str, Any],
    adi_lines: List[Dict[str, Any]],
) -> str:
    """Reconstruct paragraph text from overlapping page lines.

    Returns an empty string when span/line data is unavailable so callers can
    safely fall back to para content.
    """
    if not adi_lines:
        return ""

    para_spans = para.get("spans", [])
    if not para_spans:
        return ""

    para_ranges = [_span_range(s) for s in para_spans]
    para_ranges = [r for r in para_ranges if r is not None]
    if not para_ranges:
        return ""

    matched_lines: List[str] = []
    for line in adi_lines:
        line_text = str(line.get("content", "")).strip()
        if not line_text:
            continue

        line_spans = line.get("spans", [])
        line_ranges = [_span_range(s) for s in line_spans]
        line_ranges = [r for r in line_ranges if r is not None]
        if not line_ranges:
            continue

        if any(_spans_overlap(pr, lr) for pr in para_ranges for lr in line_ranges):
            # Keep stable order and avoid adjacent duplicates.
            if matched_lines and matched_lines[-1] == line_text:
                continue
            matched_lines.append(line_text)

    return "\n".join(matched_lines)


def _para_confidence(
    para: Dict[str, Any],
    all_words: List[Dict[str, Any]],
    page_idx: int,
) -> float:
    """Compute average word confidence for words spanning this paragraph.

    ADI attaches confidence at the word level.  This helper finds words whose
    ``pageNumber`` matches the paragraph's page and averages their confidence.
    Falls back to 1.0 when no matching words are found (e.g. ADI version does
    not include word-level confidence).
    """
    # Fast path: paragraph has a direct confidence field (some ADI versions)
    if "confidence" in para:
        try:
            return float(para["confidence"])
        except (TypeError, ValueError):
            pass

    matching = [
        float(w.get("confidence", 1.0))
        for w in all_words
        if int(w.get("pageNumber", 0)) - 1 == page_idx
        and w.get("content", "") in para.get("content", "")
    ]
    if not matching:
        return 1.0
    return sum(matching) / len(matching)
