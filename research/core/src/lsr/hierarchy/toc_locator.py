"""ToC page locator — Step 1 of the ToC extraction pipeline.

ToCLocator finds which physical pages of a PDF contain the Table of Contents.
Seven independent methods are provided; the caller selects which one to use:

locate_by_lexicon
    Lightweight keyword scan of OCR text from the first few pages.
locate_by_geometry
    Structural analysis of bounding-box alignment: wide left–right gap,
    low variance in right-edge (xmax) positions, dot-leader density.
locate_by_heading_similarity
    Character-level Levenshtein matching between ToC candidate text and
    heading-like lines found later in the document body.
locate_by_vlm
    Vision-Language Model classifies each page image as ToC or not.
locate_by_llm_text
    Text-only LLM classifies each page's OCR text as ToC or not, returning
    a confidence score.  Useful for modality ablation vs. locate_by_vlm.
locate_by_page_number_density
    Measures the fraction of text lines that end with a trailing integer
    (after optional dot leaders).  Language-agnostic; no LLM required.
locate_by_cross_reference_validity
    Validates extracted integers against the document's page count and
    checks that they form a roughly non-decreasing sequence.

All methods accept a ``List[ToCPage]`` of pre-loaded pages (produced by
``document_loader.load_from_fitz`` or ``load_from_azure_di``) and return a
``List[ToCPage]`` — the hand-off object for the next step
(ToCEntryExtractor). An empty list signals that no ToC was found.
"""

from __future__ import annotations

import re
import warnings
from typing import Any, List, Optional

from ..models import DocumentNode, NodeType
from .toc_models import ToCPage


# ---------------------------------------------------------------------------
# Default ToC keyword vocabulary
# ---------------------------------------------------------------------------
_DEFAULT_TOC_KEYWORDS = [
    "table of contents",
    "table of content",
    "contents",
    "table des matières",       # French
    "สารบัญ",                    # Thai
    "índice",                   # Spanish/Portuguese
    "inhaltsverzeichnis",       # German
    "indice",                   # Italian
    "目次",                     # Japanese
    "목차",                     # Korean
    "目录",                     # Chinese
]

# ---------------------------------------------------------------------------
# VLM prompt used by locate_by_vlm
# ---------------------------------------------------------------------------
_VLM_LOCATOR_SYSTEM_PROMPT = """\
You are a document analysis expert. Your task is to determine whether a page
image is a Table of Contents (ToC) page.

A Table of Contents page typically contains:
- A heading like "Contents", "Table of Contents", or equivalent in any language.
- A list of section or chapter titles paired with page numbers.
- Dot leaders or whitespace separating titles from page numbers.
- Hierarchical indentation for subsections.

Respond ONLY with valid JSON in this exact schema — no markdown, no commentary:
{"is_toc": true}   or   {"is_toc": false}
"""

# ---------------------------------------------------------------------------
# LLM text-only prompt used by locate_by_llm_text
# ---------------------------------------------------------------------------
_LLM_TEXT_SYSTEM_PROMPT = """\
You are a document analysis expert. Your task is to determine whether the
following OCR-extracted page text is from a Table of Contents (ToC) page.

A Table of Contents page typically contains:
- A heading like "Contents", "Table of Contents", or equivalent in any language.
- A list of section or chapter titles paired with page numbers.
- Dot leaders or whitespace separating titles from page numbers.
- Hierarchical indentation or numeric prefixes for subsections.

Respond ONLY with valid JSON in this exact schema — no markdown, no commentary:
{"is_toc": true, "confidence": 0.95}
or
{"is_toc": false, "confidence": 0.90}

The "confidence" field is a float in [0.0, 1.0] indicating how certain you are.
"""


def _levenshtein(a: str, b: str) -> int:
    """Compute the Levenshtein edit distance between two strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # dp[j] = edit distance between a[:i] and b[:j]
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + (0 if ca == cb else 1),  # substitution
            )
        prev = curr
    return prev[len(b)]


class ToCLocator:
    """Locates Table of Contents pages within a PDF.

    Parameters
    ----------
    toc_keywords:
        Vocabulary for the lexicon-based method. Defaults to common English,
        French, and Thai keywords for "Table of Contents".
    vlm_client:
        An initialised ``openai.OpenAI`` (or Azure-wrapped) client.
        Required only for :meth:`locate_by_vlm`.
    vlm_deployment:
        Model deployment name passed to the VLM client.
    llm_client:
        An initialised ``openai.OpenAI`` (or Azure-wrapped) client for
        text-only classification.  Separate from *vlm_client* so a cheaper
        text model can be used.  Required only for :meth:`locate_by_llm_text`.
    llm_deployment:
        Model deployment name passed to the text LLM client.
    lexicon_max_anchored_number_considered:
        Upper bound used by lexicon anchored-number matching. Numbers greater
        than this cap are ignored when counting anchored page-like signals.
    """

    def __init__(
        self,
        toc_keywords: Optional[List[str]] = None,
        vlm_client: Optional[Any] = None,
        vlm_deployment: str = "gpt-4.1",
        llm_client: Optional[Any] = None,
        llm_deployment: str = "gpt-4.1",
        lexicon_min_nums: int = 3,
        lexicon_fallback_require_both: bool = True,
        lexicon_cont_require_both: bool = True,
        lexicon_keyword_only: bool = False,
        lexicon_max_anchored_number_considered: int = 300,
    ) -> None:
        self.toc_keywords = [kw.lower() for kw in (toc_keywords or _DEFAULT_TOC_KEYWORDS)]
        self._vlm_client = vlm_client
        self._vlm_deployment = vlm_deployment
        self._llm_client = llm_client
        self._llm_deployment = llm_deployment
        self.lexicon_min_nums = lexicon_min_nums
        self.lexicon_fallback_require_both = lexicon_fallback_require_both
        self.lexicon_cont_require_both = lexicon_cont_require_both
        self.lexicon_keyword_only = lexicon_keyword_only
        self.lexicon_max_anchored_number_considered = (
            lexicon_max_anchored_number_considered
            if lexicon_max_anchored_number_considered > 0
            else 500
        )

        # Arabic digits only, anchored at line start or line end.
        # Optional punctuation around the number is allowed.
        self._num_start_capture_re = re.compile(
            r"^\s*[\(\[]?(\d+)[\)\].:;,\-]?(?:\s+|$)"
        )
        self._num_end_capture_re = re.compile(
            r"(?:^|\s)[\(\[]?(\d+)[\)\].:;,\-]?\s*$"
        )

        # Dot leaders must be consecutive runs (>=3 ASCII dots) or ellipsis runs.
        self._dot_run_re = re.compile(r"(?:\.{3,}|\u2026+)")

    # ------------------------------------------------------------------
    # Public methods (caller picks one)
    # ------------------------------------------------------------------

    def locate_by_lexicon(
        self,
        toc_pages: List[ToCPage],
    ) -> List[ToCPage]:
        """Find ToC pages using keyword + structural heuristics on OCR text.

        Detection logic
        ---------------
                * A page is confirmed ToC if its lowercased full text contains any
                    keyword from ``self.toc_keywords``.
                * When ``lexicon_keyword_only=True``, start and continuation both use
                    keyword matching only; fallback and continuation structure rules
                    are intentionally disabled.
                * If no keyword matches, a structural fallback checks anchored-number
                    lines and dot-run signal; combination mode is controlled by
                    ``lexicon_fallback_require_both``.
                * Once a ToC block starts, continuation is structure-only (keyword is
                    ignored) and style-aware:
                    - dot-style ToC (accepted pages with dot runs): use continuation
                        signal controlled by ``lexicon_cont_require_both``.
                    - no-dot style ToC: require anchored-number signal only.
                * Anchored-number values are filtered by
                    ``lexicon_max_anchored_number_considered`` from ``__init__``.
        * Scanning stops at the first non-matching page after the ToC block.

        Parameters
        ----------
        toc_pages:
            Pre-loaded pages from ``document_loader.load_from_fitz`` or
            ``load_from_azure_di``.

        Returns
        -------
        List[ToCPage]
            One ``ToCPage`` per detected ToC page, in document order.
        """
        return self._scan_pages(toc_pages, method="lexicon")

    def locate_by_geometry(
        self,
        toc_pages: List[ToCPage],
    ) -> List[ToCPage]:
        """Find ToC pages via bounding-box alignment analysis.

        A page is scored as a ToC candidate when *all* of the following hold
        for the blocks on that page (using normalised coordinates):

        1. **Right-edge consistency** — the standard deviation of the
           ``xmax`` (= ``x + width``) values across text blocks is small
           (< 0.05), indicating that page-number labels are right-aligned
           to a consistent column.
        2. **Left–right gap** — the median gap between the left cluster and
           the right cluster of text blocks exceeds 0.25 of the page width,
           confirming a two-column (title | page-number) layout.
        3. **Line count** — at least 4 text lines are present (too few lines
           suggest a cover page or section divider, not a ToC).

        Multi-page continuation is accepted when a page scores above 0.5
        on a weighted combination of the three criteria.

        Parameters
        ----------
        toc_pages:
            Pre-loaded pages from ``document_loader.load_from_fitz`` or
            ``load_from_azure_di``.

        Returns
        -------
        List[ToCPage]
        """
        return self._scan_pages(toc_pages, method="geometry")

    def locate_by_heading_similarity(
        self,
        toc_pages: List[ToCPage],
        all_pages: Optional[List[ToCPage]] = None,
        body_scan_pages: int = 50,
        max_edit_distance: int = 3,
    ) -> List[ToCPage]:
        """Find ToC pages by matching candidate entries to body headings.

        Strategy
        --------
        1. Scan ``toc_pages`` for candidates using keyword/structural signal.
        2. Scan the next ``body_scan_pages`` pages from ``all_pages`` to
           harvest heading-like lines: short lines (< 120 chars) that start
           with a capital letter or a numeral.
        3. For each candidate ToC page, extract its text lines that end with
           a number (potential entries). Compute the minimum Levenshtein
           distance between each candidate entry title and every body heading,
           using **normalised** distance (edit distance / max length).
        4. A ToC page is confirmed when at least 30 % of its candidate entries
           match a body heading with a normalised edit distance ≤ the threshold
           derived from ``max_edit_distance`` and the mean title length.

        Parameters
        ----------
        toc_pages:
            Pre-loaded front pages to search for ToC candidates.
        all_pages:
            All pages of the document, used to harvest body headings from
            pages after the detected ToC block.  If ``None``, the lexicon
            candidates are returned without body-heading validation.
        body_scan_pages:
            Number of pages after the candidate block to harvest body headings.
        max_edit_distance:
            Absolute Levenshtein edit-distance threshold for a match. The
            normalised threshold is ``max_edit_distance / mean_title_length``.

        Returns
        -------
        List[ToCPage]
        """
        if not toc_pages:
            return []

        candidates: List[ToCPage] = self._scan_pages(toc_pages, method="lexicon")

        if not candidates:
            return []

        toc_last_idx = candidates[-1].page_idx

        # Harvest body headings from the pages immediately after the ToC
        body_headings: List[str] = []
        if all_pages:
            body_pool = [p for p in all_pages if p.page_idx > toc_last_idx]
            for body_page in body_pool[:body_scan_pages]:
                for line_text in body_page.page_node.get_all_text().splitlines():
                    stripped = line_text.strip()
                    if (2 < len(stripped) < 120
                            and re.match(r'^[A-Z\u0E00-\u0E7F0-9]', stripped)):
                        body_headings.append(stripped.lower())

        if not body_headings:
            # Cannot validate — return lexicon candidates as-is
            return candidates

        confirmed: List[ToCPage] = []
        for toc_page in candidates:
            page_text = toc_page.page_node.get_all_text()
            # Extract candidate entry titles: lines that have a trailing number
            entry_titles: List[str] = []
            for raw_line in page_text.splitlines():
                ln = raw_line.strip()
                # Remove trailing page numbers and dot leaders
                cleaned = re.sub(r'[\.\s]*\d+\s*$', '', ln).strip().lower()
                if len(cleaned) > 3:
                    entry_titles.append(cleaned)

            if not entry_titles:
                continue

            mean_len = sum(len(t) for t in entry_titles) / len(entry_titles)
            norm_threshold = max_edit_distance / max(mean_len, 1)

            match_count = 0
            for title in entry_titles:
                best_norm = min(
                    _levenshtein(title, h) / max(len(title), len(h), 1)
                    for h in body_headings
                )
                if best_norm <= norm_threshold:
                    match_count += 1

            match_ratio = match_count / len(entry_titles)
            if match_ratio >= 0.30:
                confirmed.append(toc_page)

        return confirmed

    def locate_by_vlm(
        self,
        toc_pages: List[ToCPage],
    ) -> List[ToCPage]:
        """Find ToC pages by asking a Vision-Language Model.

        Each page image (pre-rendered PNG bytes stored in
        ``ToCPage.page_image``) is sent to the configured VLM with a binary
        classification prompt.  Pages classified as ``is_toc: true`` are
        collected and returned.

        Multi-page continuation: once the VLM confirms a ToC page, the
        immediately following pages are also sent to the VLM. Scanning stops
        at the first page classified as ``is_toc: false`` after a confirmed
        ToC block.

        Parameters
        ----------
        toc_pages:
            Pre-loaded pages.  Each page must have ``page_image`` populated
            (load with ``render_images=True`` in ``document_loader``).

        Returns
        -------
        List[ToCPage]

        Raises
        ------
        RuntimeError
            When no ``vlm_client`` was provided at construction time.
        """
        import base64
        import json

        if self._vlm_client is None:
            raise RuntimeError(
                "locate_by_vlm requires a vlm_client. "
                "Pass azure_openai_endpoint and azure_openai_key to ToCPipeline."
            )

        result: List[ToCPage] = []
        in_toc = False

        for toc_page in toc_pages:
            if toc_page.page_image is None:
                warnings.warn(
                    f"locate_by_vlm: page_image is None for page {toc_page.page_idx}. "
                    "Load pages with render_images=True to use this method.",
                    stacklevel=2,
                )
                continue

            img_b64 = base64.b64encode(toc_page.page_image).decode()

            response = self._vlm_client.chat.completions.create(
                model=self._vlm_deployment,
                messages=[
                    {"role": "system", "content": _VLM_LOCATOR_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                            },
                            {
                                "type": "text",
                                "text": "Is this page a Table of Contents page?",
                            },
                        ],
                    },
                ],
                temperature=0,
                max_completion_tokens=16,
            )
            raw = response.choices[0].message.content or ""
            try:
                parsed = json.loads(raw)
                is_toc = bool(parsed.get("is_toc", False))
            except (json.JSONDecodeError, AttributeError):
                is_toc = False

            if is_toc:
                result.append(toc_page)
                in_toc = True
            elif in_toc:
                break  # first non-ToC page after the block — stop

        return result

    def locate_by_llm_text(
        self,
        toc_pages: List[ToCPage],
        confidence_threshold: float = 0.5,
    ) -> List[ToCPage]:
        """Find ToC pages by sending OCR text to a text-only LLM.

        Each page's extracted text is sent to the configured LLM client
        (``llm_client``) as a plain-text classification request — no image
        encoding required.  The LLM returns a JSON object with ``is_toc``
        (bool) and ``confidence`` (float), and a page is accepted when both
        ``is_toc=True`` and ``confidence >= confidence_threshold``.

        This method is useful for ablation studies comparing text-only LLM
        classification vs. vision-based classification
        (:meth:`locate_by_vlm`).

        Parameters
        ----------
        toc_pages:
            Pre-loaded pages from ``document_loader.load_from_fitz`` or
            ``load_from_azure_di``.
        confidence_threshold:
            Minimum confidence score (0.0–1.0) required to accept a page as
            a ToC page.  Lower values increase recall at the cost of
            precision.

        Returns
        -------
        List[ToCPage]

        Raises
        ------
        RuntimeError
            When no ``llm_client`` was provided at construction time.
        """
        import json

        if self._llm_client is None:
            raise RuntimeError(
                "locate_by_llm_text requires an llm_client. "
                "Pass azure_llm_endpoint and azure_llm_key to ToCPipeline."
            )

        result: List[ToCPage] = []
        in_toc = False

        for toc_page in toc_pages:
            # Truncate to avoid excessive token usage
            page_text = toc_page.page_node.get_all_text()[:3000]

            response = self._llm_client.chat.completions.create(
                model=self._llm_deployment,
                messages=[
                    {"role": "system", "content": _LLM_TEXT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            "Classify the following page text:\n\n"
                            f"{page_text}"
                        ),
                    },
                ],
                temperature=0,
                max_completion_tokens=32,
            )
            raw = response.choices[0].message.content or ""
            try:
                parsed = json.loads(raw)
                is_toc = bool(parsed.get("is_toc", False))
                confidence = float(parsed.get("confidence", 0.0))
            except (json.JSONDecodeError, AttributeError, ValueError):
                is_toc = False
                confidence = 0.0

            if is_toc and confidence >= confidence_threshold:
                result.append(toc_page)
                in_toc = True
            elif in_toc:
                break  # first non-ToC page after the block — stop

        return result

    def locate_by_page_number_density(
        self,
        toc_pages: List[ToCPage],
        density_threshold: float = 0.25,
    ) -> List[ToCPage]:
        """Find ToC pages by measuring the density of line-terminal numbers.

        On a ToC page, nearly every line ends with a page number (after
        optional dot leaders).  This method counts the fraction of text lines
        matching the pattern ``r'[\\.\\s]*\\d+\\s*$'`` (a trailing integer,
        possibly preceded by dot characters or whitespace) and accepts the
        page as a ToC candidate when the ratio meets *density_threshold*.

        This signal is fully language-agnostic and requires no LLM or VLM.
        It is robust on continuation ToC pages (pages 2, 3 of a long ToC)
        that lack the "Table of Contents" heading.

        Parameters
        ----------
        toc_pages:
            Pre-loaded pages from ``document_loader.load_from_fitz`` or
            ``load_from_azure_di``.
        density_threshold:
            Fraction of lines that must end with a number for the page to be
            considered a ToC candidate. Default is 0.25 for the Azure DI
            FINCIAL 2568 tuning baseline.

        Returns
        -------
        List[ToCPage]
        """
        result: List[ToCPage] = []
        in_toc = False

        for toc_page in toc_pages:
            page_text = toc_page.page_node.get_all_text().lower()
            is_toc = self._is_toc_by_page_number_density(page_text, density_threshold)

            if is_toc:
                result.append(toc_page)
                in_toc = True
            elif in_toc:
                # Relaxed continuation: accept at 40 % of the start threshold.
                # Multi-page ToC tail pages tend to be sparser than the first
                # ToC page, especially under OCR line merging.
                is_continuation = self._is_toc_by_page_number_density(
                    page_text, density_threshold * 0.4
                )
                if is_continuation:
                    result.append(toc_page)
                else:
                    break

        return result

    def locate_by_cross_reference_validity(
        self,
        toc_pages: List[ToCPage],
        total_pages: int,
        validity_threshold: float = 0.60,
        monotone_tolerance: float = 0.15,
    ) -> List[ToCPage]:
        """Find ToC pages by validating page-number range and monotonicity.

        This method exploits two properties unique to ToC page numbers:

        1. **Validity** — the integers on the page should be plausible page
           numbers, i.e. they fall within ``[1, total_pages]`` of the
           document.  Non-ToC pages with numbers (financial tables, years,
           identifiers) tend to have many out-of-range values.
        2. **Monotonicity** — ToC entries are listed in document order, so
           the sequence of integers should be roughly non-decreasing.  The
           *monotone_tolerance* parameter allows a small fraction of
           descending pairs (e.g. from section numbers interleaved with page
           numbers).

        Both signals must pass for a page to be accepted.

        Parameters
        ----------
        toc_pages:
            Pre-loaded pages from ``document_loader.load_from_fitz`` or
            ``load_from_azure_di``.
        total_pages:
            Total number of physical pages in the document (used as the
            upper bound for valid page numbers).
        validity_threshold:
            Minimum fraction of all extracted integers that must lie in
            ``[1, total_pages]``.  Default is 0.60.
        monotone_tolerance:
            Maximum fraction of consecutive pairs ``(n_i, n_{i+1})`` that
            may be descending (``n_{i+1} < n_i``).  Default is 0.15,
            i.e. at most 15 % of pairs may go down.

        Returns
        -------
        List[ToCPage]
        """
        result: List[ToCPage] = []
        in_toc = False

        for toc_page in toc_pages:
            page_text = toc_page.page_node.get_all_text().lower()
            is_toc = self._is_toc_by_cross_reference_validity(
                page_text, total_pages, validity_threshold, monotone_tolerance
            )

            if is_toc:
                result.append(toc_page)
                in_toc = True
            elif in_toc:
                break

        return result

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _max_valid_page_number(self) -> int:
        """Return max accepted page number for anchored-number matching."""
        return self.lexicon_max_anchored_number_considered

    def _line_anchored_numbers(self, line: str) -> List[int]:
        """Extract numbers anchored at line start or line end."""
        s = line.strip()
        if not s:
            return []

        nums: List[int] = []
        m_start = self._num_start_capture_re.match(s)
        if m_start:
            nums.append(int(m_start.group(1)))

        m_end = self._num_end_capture_re.search(s)
        if m_end:
            n_end = int(m_end.group(1))
            if n_end not in nums:
                nums.append(n_end)

        return nums

    def _line_has_anchored_number(
        self,
        line: str,
    ) -> bool:
        """Return True when a line has a valid anchored page-like number."""
        max_valid = self._max_valid_page_number()
        nums = self._line_anchored_numbers(line)
        return any(1 <= n <= max_valid for n in nums)

    def _anchored_number_count(
        self,
        page_text: str,
    ) -> int:
        """Count lines that contain valid anchored page-like numbers."""
        return sum(
            1
            for line in page_text.splitlines()
            if self._line_has_anchored_number(line)
        )

    def _dot_run_count(self, page_text: str) -> int:
        """Count dot-run occurrences used by ToC leader formatting."""
        return len(self._dot_run_re.findall(page_text))

    def _primary_match(self, page_text: str) -> Optional[str]:
        """Return matched keyword for lexicon start signal, else None."""
        for kw in self.toc_keywords:
            if kw in page_text:
                return kw
        return None

    def _fallback_match(
        self,
        page_text: str,
    ) -> bool:
        """Return True when structural fallback signal matches."""
        nums_ok = self._anchored_number_count(page_text) > self.lexicon_min_nums
        dots_ok = self._dot_run_count(page_text) > 0
        if self.lexicon_fallback_require_both:
            return nums_ok and dots_ok
        return nums_ok or dots_ok

    def _continuation_match(
        self,
        page_text: str,
    ) -> bool:
        """Return True when dot-style continuation signal matches."""
        nums_ok = self._anchored_number_count(page_text) > self.lexicon_min_nums
        dots_ok = self._dot_run_count(page_text) > 0
        if self.lexicon_cont_require_both:
            return nums_ok and dots_ok
        return nums_ok or dots_ok

    def _is_toc_by_geometry(self, page_node: DocumentNode) -> bool:
        """Return True when the page layout matches a typical ToC geometry.

        Uses normalised bounding boxes from the page node's TEXT_BLOCK
        children.  All coordinates are already in [0, 1] range so the
        thresholds are resolution-independent.
        """
        import statistics

        blocks = [c for c in page_node.children if c.node_type == NodeType.TEXT_BLOCK]
        if len(blocks) < 4:
            return False

        xmax_vals = [b.bbox.x + b.bbox.width for b in blocks]
        x_vals = [b.bbox.x for b in blocks]

        try:
            xmax_std = statistics.stdev(xmax_vals)
        except statistics.StatisticsError:
            return False

        # Split blocks into left cluster (x < 0.5) and right cluster (x >= 0.5)
        left_x = [x for x in x_vals if x < 0.5]
        right_x = [x for x in x_vals if x >= 0.5]

        if not left_x or not right_x:
            return False

        gap = statistics.median(right_x) - statistics.median(left_x)

        right_edge_consistent = xmax_std < 0.05
        has_two_columns = gap > 0.25
        enough_lines = len(blocks) >= 4

        return right_edge_consistent and has_two_columns and enough_lines

    def _is_toc_by_page_number_density(
        self,
        page_text: str,
        threshold: float,
    ) -> bool:
        """Return True when the fraction of lines ending with a number meets *threshold*.

        A line "ends with a number" when it matches the pattern
        ``r'[\\.\\s]*\\d+\\s*$'`` — a trailing integer optionally preceded by
        dot-leader characters or whitespace.
        """
        lines = [ln.strip() for ln in page_text.splitlines() if ln.strip()]
        if not lines:
            return False
        trailing_number = re.compile(r'[.\s]*\d+\s*$')
        count = sum(1 for ln in lines if trailing_number.search(ln))
        return (count / len(lines)) >= threshold

    def _is_toc_by_cross_reference_validity(
        self,
        page_text: str,
        total_pages: int,
        validity_threshold: float,
        monotone_tolerance: float,
    ) -> bool:
        """Return True when integers on the page are valid page numbers in
        a roughly non-decreasing sequence.

        Parameters
        ----------
        page_text:
            Full lowercased OCR text of the page.
        total_pages:
            Total number of physical pages in the document (used as the
            upper bound for valid page numbers).
        validity_threshold:
            Minimum fraction of all integers that must lie in
            ``[1, total_pages]``.
        monotone_tolerance:
            Maximum fraction of consecutive pairs allowed to be descending.
        """
        nums = [int(m) for m in re.findall(r'\b\d+\b', page_text)]
        if len(nums) < 3:
            return False

        # Signal 1 — validity
        valid_count = sum(1 for n in nums if 1 <= n <= total_pages)
        if (valid_count / len(nums)) < validity_threshold:
            return False

        # Signal 2 — monotonicity over the valid subset
        valid_nums = [n for n in nums if 1 <= n <= total_pages]
        if len(valid_nums) < 2:
            return True  # validity passed; nothing to compare
        descending_pairs = sum(
            1 for a, b in zip(valid_nums, valid_nums[1:]) if b < a
        )
        monotone_fraction = descending_pairs / (len(valid_nums) - 1)
        return monotone_fraction <= monotone_tolerance

    def _scan_pages(
        self,
        toc_pages: List[ToCPage],
        method: str,
    ) -> List[ToCPage]:
        """Core scan loop shared by lexicon and geometry methods."""
        result: List[ToCPage] = []
        in_toc = False
        accepted_pages_with_dots = 0

        for toc_page in toc_pages:
            page_text = toc_page.page_node.get_all_text().lower()

            if method == "geometry":
                is_toc = self._is_toc_by_geometry(toc_page.page_node)
            elif method == "lexicon" and self.lexicon_keyword_only:
                # Pure lexicon mode: disable fallback/continuation structure gates.
                is_toc = self._primary_match(page_text) is not None
            elif not in_toc:
                # Start signal: keyword or structural fallback.
                kw = self._primary_match(page_text)
                is_toc = kw is not None or self._fallback_match(page_text)
            else:
                # Continuation is structure-only and style-aware.
                if accepted_pages_with_dots > 0:
                    is_toc = self._continuation_match(page_text)
                else:
                    # No-dot style: rely on anchored numbers only.
                    is_toc = self._anchored_number_count(page_text) > self.lexicon_min_nums

            if is_toc:
                result.append(toc_page)
                in_toc = True
                if method == "lexicon" and self._dot_run_count(page_text) > 0:
                    accepted_pages_with_dots += 1
            elif in_toc:
                break  # first clean page after ToC block - stop

        return result
