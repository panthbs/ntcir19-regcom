"""Document-level Table of Contents extraction helpers.

This module keeps the full document-centric extraction workflow for callers
that need direct access to detection, entry parsing, and structural skeleton
construction in one class. Prefer :class:`~lsr.hierarchy.ToCPipeline` when you
want the modular orchestrator API.
"""

from typing import List, Optional, Dict, Tuple
import base64
import json
import os
import re
import warnings
from dataclasses import dataclass, field

from ..models import DocumentNode, NodeType, StructuralUnit, DocumentGraph, BoundingBox, TextStyle


# VLM system prompt used by ToCExtractor._extract_entries_vlm
_VLM_TOC_SYSTEM_PROMPT = """\
You are a document analysis expert that extracts table of contents (ToC) information
from document page images.

CRITICAL RULES — read carefully before producing output:
1. When a section number is present, the entry title MUST include BOTH the section number
   AND the section name combined as a single string, e.g. "1 Introduction" or "2.3 Methods".
   A section number is a hierarchical alphanumeric identifier found on the LEFT side of the
   entry such as "1", "2.3", "A.1". It is NOT the page destination number shown on the RIGHT
   side of the entry. If there is no section number, use only the section name. NEVER emit
   a bare number like "1" or "2.3" alone as a title.
2. If two or more text fragments on the page share the same vertical position (y ± 0.01)
   they belong to the same ToC entry — combine them left-to-right into one title string.
3. Ignore decorative dots/leaders between a title and its page number.
4. The "page_number" field must be the integer page number shown on the right side of
   the ToC entry (NOT the physical page of the ToC itself).
5. Infer the nesting level from visual indentation, font size, and numbering depth:
   level 1 = top-level chapters / sections
   level 2 = subsections
   level 3 = sub-subsections
6. Some ToC entries are GROUP HEADERS — they label a group of sub-entries but have no
   page number of their own. For these, set "page_number" to null (JSON null, not a string).
   Do NOT skip them — they are essential for understanding document structure.
7. Include ALL entries visible on the page, including group headers with null page_number.

Return ONLY valid JSON — no markdown fences, no commentary — in this exact schema:
{
  "entries": [
    {"level": <int>, "title": "<section_number + space + section_name>", "page_number": <int or null>},
    ...
  ]
}"""


class PageOffsetError(Exception):
    """Base class for page-offset detection errors."""


class PageNumberNodesNotFoundError(PageOffsetError):
    """Raised when no PAGE_NUMBER nodes are found after the TOC.

    The user should set ``doc_graph.page_offset`` manually before calling
    ``extract_from_document()`` (or ``compute_page_offset()``) again.

    Example::

        doc_graph.page_offset = 2  # cover + blank page before logical page 1
        extractor.extract_from_document(pages, doc_graph)
    """


class PageOffsetMismatchError(PageOffsetError):
    """Raised when PAGE_NUMBER nodes near the end of the document do not
    confirm the offset derived from the first post-TOC page number node.

    The user should inspect the PDF and set ``doc_graph.page_offset`` manually.

    Example::

        doc_graph.page_offset = 3  # set after manual inspection
        extractor.extract_from_document(pages, doc_graph)
    """


class PageGapAmbiguityError(PageOffsetError):
    """Raised when there are more physical pages between two anchors than the
    logical gap between them can account for (1-to-1 interpolation is impossible
    and the correct assignment is ambiguous).

    Example: logical pages jump from 20 → 25 (gap=5) but 10 physical pages lie
    between the two PAGE_NUMBER anchors — we cannot decide which 5 physical
    pages map to which of 20..25.

    Inspect the PDF at the indicated range and either:
    - Insert manual PAGE_NUMBER metadata for the intermediate pages, or
    - Set ``doc_graph.page_offset`` to use the legacy single-offset fallback.
    """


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
    surrounding PAGE_NUMBER nodes (see ``_classify_roman_context`` and
    ``build_physical_to_logical_map``).  This function marks candidate labels
    as ``"roman"``; the map builder demotes them to ``None`` when they are
    isolated.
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


@dataclass
class ToCEntry:
    """A single entry in the table of contents."""
    title: str
    page_number: Optional[int] = None  # ordinal within the scheme; None for headerless entries
    page_label: str = ""   # raw label as it appears in the TOC (e.g. "iv", "A-3")
    page_scheme: str = "arabic"  # one of PAGE_SCHEMES / "alpha-X"
    level: int = 1  # Indentation level (1=Chapter, 2=Section, etc.)
    section_number: str = ""
    confidence: float = 1.0
    pdf_page_start: Optional[int] = None  # physical 0-based PDF page index
    pdf_page_end: Optional[int] = None    # physical 0-based PDF page index (inclusive)


class ToCExtractor:
    """Extracts Table of Contents and builds structural skeleton.
    
    Strategy:
    1. Detect ToC page (look for patterns like "Contents", "Table of Contents")
    2. Parse entries (title + page number pairs)
    3. Infer hierarchy from indentation or numbering
    4. Create StructuralUnit objects forming document skeleton
    """
    
    def __init__(
        self,
        toc_keywords: Optional[List[str]] = None,
        page_num_pattern: Optional[str] = None,
        azure_openai_endpoint: Optional[str] = None,
        azure_openai_key: Optional[str] = None,
        azure_openai_deployment: Optional[str] = None,
    ):
        """Initialize ToC extractor.

        Args:
            toc_keywords: Keywords indicating ToC page (e.g., "Contents", "Table of Contents")
            page_num_pattern: Regex pattern for page numbers
            azure_openai_endpoint: Azure OpenAI base URL (or set AZURE_OPENAI_ENDPOINT env var).
                When provided together with *azure_openai_key*, level inference uses the VLM
                instead of rule-based heuristics.
            azure_openai_key: Azure OpenAI API key (or set AZURE_OPENAI_API_KEY env var).
            azure_openai_deployment: Model deployment name (default ``gpt-4.1``).
        """
        self.toc_keywords = toc_keywords or [
            "table of contents",
            "contents",
            "table des matières",  # French
            "สารบัญ",  # Thai
        ]
        self.page_num_pattern = page_num_pattern or r"\.{2,}[\s]*(\d+)$|^(\d+)[\s]*\.{2,}"

        # VLM configuration (optional – falls back to text-only extraction when absent)
        _endpoint = azure_openai_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        _key = azure_openai_key or os.environ.get("AZURE_OPENAI_API_KEY", "")
        self._vlm_deployment = (
            azure_openai_deployment
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
        )
        self._vlm_client = None
        if _endpoint and _key:
            try:
                from openai import OpenAI
                self._vlm_client = OpenAI(base_url=_endpoint, api_key=_key)
            except ImportError:
                warnings.warn(
                    "openai package not installed; VLM level inference disabled. "
                    "Install with: pip install openai",
                    stacklevel=2,
                )

        # Set by extract_from_path; 0-based physical page indices, None before first call
        self.last_toc_first_page: Optional[int] = None
        self.last_toc_last_page: Optional[int] = None

    def detect_toc_page(self, page: DocumentNode) -> bool:
        """Detect if a page is a Table of Contents page.
        
        Args:
            page: Page node to check
            
        Returns:
            True if page appears to be ToC
        """
        page_text = page.get_all_text().lower()
        
        # Check for ToC keywords
        has_keyword = any(kw in page_text for kw in self.toc_keywords)
        
        # Check for multiple page number patterns (strong indicator)
        page_numbers = re.findall(r'\b\d+\b', page_text)
        has_many_numbers = len(page_numbers) > 5
        
        # Check for dotted lines (common in ToC)
        has_dots = '...' in page_text or '…' in page_text
        
        # A known keyword is definitive on its own; structural fallback needs both signals
        return has_keyword or (has_many_numbers and has_dots)
    
    def extract_entries(self, page: DocumentNode) -> List[ToCEntry]:
        """Extract ToC entries from a page.
        
        Args:
            page: ToC page node
            
        Returns:
            List of ToC entries with titles and page numbers
        """
        entries = []
        
        # Get all text blocks from the page
        text_blocks = [
            node for node in page.get_descendants()
            if node.node_type in [NodeType.TEXT, NodeType.TEXT_BLOCK, NodeType.PARAGRAPH]
            and node.text.strip()
        ]
        
        for block in text_blocks:
            text = block.text.strip()

            # Try to extract page label (may be arabic, roman, or alpha)
            # Extend pattern to also match roman numerals and alpha labels
            extended_pattern = (
                r'\.{2,}[\s]*([A-Za-z]-\d+|[ivxlcdmIVXLCDM]+|\d+)$'
                r'|^([A-Za-z]-\d+|[ivxlcdmIVXLCDM]+|\d+)[\s]*\.{2,}'
            )
            page_match = re.search(extended_pattern, text)

            if page_match:
                # Dot-leader pattern: extract raw_label and clean title
                raw_label = None
                for group in page_match.groups():
                    if group:
                        raw_label = group.strip()
                        break
                if raw_label is None:
                    continue
                title = re.sub(extended_pattern, '', text)
                title = re.sub(r'\.{2,}', '', title)
                title = title.strip()
            else:
                # Fallback: normalize internal whitespace, then match trailing page number.
                # Handles PDFs where title and number are separated by many spaces/newlines.
                text_norm = re.sub(r'\s+', ' ', text).strip()
                space_match = re.search(r'^(.+)\s(\d{1,4})\s*$', text_norm)
                if space_match and len(space_match.group(1).strip()) > 2:
                    raw_label = space_match.group(2)
                    title = space_match.group(1).strip()
                else:
                    # No trailing page number — include as a section header so
                    # annotators can fill in page references manually.
                    # Skip TOC keyword headings (e.g. "สารบัญ") and very short strings.
                    if (len(text_norm) > 4
                            and not text_norm.isdigit()
                            and text_norm.lower() not in self.toc_keywords):
                        level = self._infer_level(text, block)
                        sec_match = re.match(r'^(\d+(?:\.\d+)*)\.?\s+(.*)', text_norm)
                        if sec_match:
                            section_number = sec_match.group(1)
                            title_h = sec_match.group(2).strip()
                        else:
                            section_number = ""
                            title_h = text_norm
                        entries.append(ToCEntry(
                            title=title_h,
                            page_number=None,
                            page_label="",
                            page_scheme="arabic",
                            level=level,
                            section_number=section_number,
                            confidence=block.confidence if hasattr(block, 'confidence') else 1.0,
                        ))
                    continue

            if not title:
                continue

            parsed = parse_page_label(raw_label)
            if parsed is None:
                warnings.warn(
                    f"extract_entries: unrecognised page label {raw_label!r} in TOC — skipping entry.",
                    stacklevel=2,
                )
                continue

            page_scheme, page_num = parsed

            # Extract section number prefix (e.g. "1.2.3 Some Title" → "1.2.3")
            sec_match = re.match(r'^(\d+(?:\.\d+)*)\.?\s+(.*)', title)
            if sec_match:
                section_number = sec_match.group(1)
                title = sec_match.group(2).strip()
            else:
                section_number = ""

            # Infer level from indentation or numbering
            level = self._infer_level(text, block)

            entries.append(ToCEntry(
                title=title,
                page_number=page_num,
                page_label=raw_label,
                page_scheme=page_scheme,
                level=level,
                section_number=section_number,
                confidence=block.confidence if hasattr(block, 'confidence') else 1.0,
            ))

        return entries
    
    def _infer_level(self, text: str, node: DocumentNode) -> int:
        """Infer hierarchy level from text formatting.
        
        Args:
            text: Entry text
            node: Entry node (for accessing bbox, style)
            
        Returns:
            Hierarchy level (1=top level, 2=section, etc.)
        """
        # Strategy 1: Check for numbering patterns
        # "1." or "1.1" or "1.1.1"
        numbering_match = re.match(r'^(\d+(?:\.\d+)*)\s', text)
        if numbering_match:
            dots = numbering_match.group(1).count('.')
            return dots + 1
        
        # Strategy 2: Use indentation (x position)
        if node.bbox:
            x = node.bbox.x
            # Simple thresholds
            if x < 0.1:
                return 1
            elif x < 0.15:
                return 2
            elif x < 0.2:
                return 3
            else:
                return 4
        
        # Strategy 3: Use font size
        if node.style and node.style.font_size:
            if node.style.font_size > 14:
                return 1
            elif node.style.font_size > 12:
                return 2
            else:
                return 3
        
        # Default: assume level 1
        return 1
    
    # ------------------------------------------------------------------
    # Multi-scheme physical → logical page map (primary path)
    # ------------------------------------------------------------------

    def build_physical_to_logical_map(
        self,
        doc_graph: DocumentGraph,
        toc_last_physical_page: int,
    ) -> Dict[int, Tuple[str, int]]:
        """Build a mapping from physical (0-based) page index to
        ``(scheme, ordinal)`` using PAGE_NUMBER nodes as anchors.

        Algorithm
        ---------
        1. Collect all PAGE_NUMBER nodes after the TOC, parse their labels.
           Non-parseable labels emit a warning and are skipped.
        2. Sort anchors by physical page.
        3. Group consecutive anchors that share the same scheme into *runs*.
           A scheme transition is detected when the parsed scheme changes
           (arabic → roman, roman → alpha-A, etc.).
        4. Within each run apply three-case gap classification between
           consecutive anchor pairs::

               Case 1 – logical gap == 0  (phys_B - phys_A > log_B - log_A == 0):
                         All physical pages in the gap inherit log_A.
               Case 2 – logical gap == physical gap  (1-to-1):
                         Interpolate: phys_A+k → log_A+k.
               Case 3 – logical gap < physical gap  (ambiguous):
                         Raise PageGapAmbiguityError.

        5. Physical pages before the very first anchor (including those before
           the TOC) are left as ``None`` (no scheme assignment).
        6. Physical pages after the last anchor inherit the last anchor's value.

        Parameters
        ----------
        doc_graph:
            Document graph containing PAGE_NUMBER nodes.
        toc_last_physical_page:
            Physical 0-based index of the last TOC page.  Only nodes whose
            ``bbox.page`` is strictly greater than this value are considered.

        Returns
        -------
        dict mapping physical page index → ``(scheme, ordinal)``.
        Pages with no mapping are absent from the dict (treat as ``None``).

        Raises
        ------
        PageNumberNodesNotFoundError
            When no parseable PAGE_NUMBER nodes exist after the TOC.
        PageGapAmbiguityError
            When a gap between two anchors has more physical pages than
            the logical gap can accommodate (Case 3).
        """
        # --- 1. Collect and parse PAGE_NUMBER nodes after TOC ---------------
        raw_anchors: List[Tuple[int, str, int]] = []  # (phys_page, scheme, ordinal)
        for n in doc_graph.nodes.values():
            if (
                n.node_type != NodeType.PAGE_NUMBER
                or n.bbox is None
                or n.bbox.page <= toc_last_physical_page
            ):
                continue
            parsed = parse_page_label(n.text)
            if parsed is None:
                warnings.warn(
                    f"build_physical_to_logical_map: PAGE_NUMBER node on physical "
                    f"page {n.bbox.page} has unrecognisable label {n.text!r} — skipped.",
                    stacklevel=2,
                )
                continue
            raw_anchors.append((n.bbox.page, parsed[0], parsed[1]))

        if not raw_anchors:
            raise PageNumberNodesNotFoundError(
                f"No parseable PAGE_NUMBER nodes found after physical page "
                f"{toc_last_physical_page}.  "
                "Please set doc_graph.page_offset manually before retrying."
            )

        # Deduplicate: if multiple nodes on the same physical page, keep the
        # one with the lowest ordinal (most conservative).
        anchors_by_page: Dict[int, Tuple[str, int]] = {}
        for phys, scheme, ordinal in raw_anchors:
            if phys not in anchors_by_page:
                anchors_by_page[phys] = (scheme, ordinal)

        sorted_anchors: List[Tuple[int, str, int]] = [
            (phys, scheme, ordinal)
            for phys, (scheme, ordinal) in sorted(anchors_by_page.items())
        ]

        # --- 2. Detect scheme transitions and validate Roman candidates ------
        # Roman numeral heuristic: only accept a "roman" label if at least one
        # immediate neighbour (adjacent physical anchor) is also "roman".
        validated: List[Tuple[int, str, int]] = []
        for idx, (phys, scheme, ordinal) in enumerate(sorted_anchors):
            if scheme == "roman":
                prev_roman = (
                    idx > 0 and sorted_anchors[idx - 1][1] == "roman"
                )
                next_roman = (
                    idx < len(sorted_anchors) - 1
                    and sorted_anchors[idx + 1][1] == "roman"
                )
                if not (prev_roman or next_roman):
                    warnings.warn(
                        f"build_physical_to_logical_map: isolated Roman numeral "
                        f"{sorted_anchors[idx][0]} (physical page {phys}) has no "
                        "Roman neighbours — reclassifying as arabic.",
                        stacklevel=2,
                    )
                    scheme = "arabic"
            validated.append((phys, scheme, ordinal))

        # --- 3. Build the physical → logical map ----------------------------
        phys_to_log: Dict[int, Tuple[str, int]] = {}

        # Segment validated anchors into scheme-homogeneous runs.
        # A run ends when the scheme changes.
        runs: List[List[Tuple[int, str, int]]] = []
        current_run: List[Tuple[int, str, int]] = []
        for anchor in validated:
            if current_run and anchor[1] != current_run[-1][1]:
                runs.append(current_run)
                current_run = []
            current_run.append(anchor)
        if current_run:
            runs.append(current_run)

        for run in runs:
            scheme = run[0][1]
            for i, (phys_a, _, log_a) in enumerate(run):
                # Map the anchor itself
                phys_to_log[phys_a] = (scheme, log_a)

                if i + 1 >= len(run):
                    break

                phys_b, _, log_b = run[i + 1]
                phys_gap = phys_b - phys_a - 1   # physical pages between anchors
                log_gap = log_b - log_a           # logical step between anchors

                if phys_gap == 0:
                    # No pages between anchors — nothing to fill.
                    continue

                if log_gap <= 0:
                    # Case 1: logical gap is 0 (or anchors are same logical page).
                    # All intermediate physical pages inherit log_a.
                    for k in range(1, phys_gap + 1):
                        phys_to_log[phys_a + k] = (scheme, log_a)

                elif log_gap == phys_gap:
                    # Case 2: 1-to-1 interpolation.
                    for k in range(1, phys_gap + 1):
                        phys_to_log[phys_a + k] = (scheme, log_a + k)

                elif log_gap > phys_gap:
                    # More logical pages than physical — impossible situation,
                    # but not ambiguous from our direction; fill 1-to-1 and
                    # the remainder won't appear in the map.
                    for k in range(1, phys_gap + 1):
                        phys_to_log[phys_a + k] = (scheme, log_a + k)

                else:
                    # Case 3: log_gap < phys_gap → ambiguous.
                    raise PageGapAmbiguityError(
                        f"Ambiguous page gap in scheme '{scheme}': "
                        f"physical pages {phys_a + 1}–{phys_b - 1} "
                        f"({phys_gap} pages) cannot be unambiguously mapped to "
                        f"logical pages {log_a + 1}–{log_b - 1} "
                        f"({log_gap - 1} available slots).\n"
                        "Inspect the PDF for unnumbered inserts and either:\n"
                        "  • add manual PAGE_NUMBER metadata for those pages, or\n"
                        "  • set doc_graph.page_offset to use the legacy fallback."
                    )

        # After last anchor: fill remaining physical pages with last anchor value.
        last_phys, last_scheme, last_log = validated[-1]
        for phys in range(last_phys + 1, doc_graph.num_pages):
            phys_to_log[phys] = (last_scheme, last_log)

        return phys_to_log

    def resolve_structural_units(
        self,
        doc_graph: DocumentGraph,
        phys_to_log: Dict[int, Tuple[str, int]],
    ) -> None:
        """Set ``pdf_page_start`` / ``pdf_page_end`` on every StructuralUnit
        using the physical-to-logical map built by
        :meth:`build_physical_to_logical_map`.

        For each unit the method finds the first and last physical page whose
        ``(scheme, ordinal)`` matches the unit's ``page_scheme`` and falls
        within ``[page_start, page_end]``.

        Units whose scheme is not present in the map (e.g. an appendix scheme
        that was never detected as a PAGE_NUMBER node) are left with
        ``pdf_page_start = None``.
        """
        # Build reverse map: scheme → sorted list of (ordinal, phys_page)
        scheme_phys: Dict[str, List[Tuple[int, int]]] = {}
        for phys, (scheme, ordinal) in phys_to_log.items():
            scheme_phys.setdefault(scheme, []).append((ordinal, phys))
        for scheme in scheme_phys:
            scheme_phys[scheme].sort()

        max_page = max(doc_graph.num_pages - 1, 0)

        for unit in doc_graph.structural_units.values():
            if unit.level == 0:
                # Root unit — span the whole document
                unit.pdf_page_start = 0
                unit.pdf_page_end = max_page
                continue

            entries_for_scheme = scheme_phys.get(unit.page_scheme)
            if not entries_for_scheme:
                # Scheme not found in map — leave unresolved
                continue

            page_end = unit.page_end if unit.page_end is not None else entries_for_scheme[-1][0]

            # Find physical pages whose ordinal falls in [page_start, page_end]
            matching_phys = [
                phys for ordinal, phys in entries_for_scheme
                if unit.page_start <= ordinal <= page_end
            ]

            if matching_phys:
                unit.pdf_page_start = min(matching_phys)
                unit.pdf_page_end = max(matching_phys)
            # else: no matching physical pages — leave None

    # ------------------------------------------------------------------
    # Legacy single-offset path (fallback when no PAGE_NUMBER nodes)
    # ------------------------------------------------------------------

    def compute_page_offset(
        self,
        doc_graph: DocumentGraph,
        toc_last_physical_page: int,
        validation_sample_size: int = 5,
    ) -> int:
        """Detect and store the offset between logical TOC page numbers and
        physical 0-based PDF page indices.

        The offset satisfies::

            pdf_page_index = toc_page_number - 1 + page_offset

        If ``doc_graph.page_offset`` is already non-zero it is treated as a
        manual override and used as-is (no detection or validation is
        performed). This lets the caller bypass auto-detection by setting the
        field before calling this method.

        Args:
            doc_graph: Document graph containing PAGE_NUMBER nodes.
            toc_last_physical_page: Physical 0-based index of the last TOC page.
                Only PAGE_NUMBER nodes whose ``bbox.page`` is strictly greater
                than this value are considered.
            validation_sample_size: Number of PAGE_NUMBER nodes taken from near
                the *end* of the document to validate the detected offset.

        Returns:
            The resolved ``page_offset`` (also stored on ``doc_graph``).

        Raises:
            PageNumberNodesNotFoundError: No PAGE_NUMBER nodes found after the
                TOC — the user must set ``doc_graph.page_offset`` manually.
            PageOffsetMismatchError: Validation nodes near the end of the
                document do not all agree with the detected offset — the user
                should inspect the PDF and set ``doc_graph.page_offset``
                manually.
        """
        # --- Manual override: skip detection entirely ---
        if doc_graph.page_offset != 0:
            # Still populate pdf_page fields and return early.
            self._apply_offset_to_units(doc_graph)
            return doc_graph.page_offset

        # --- Gather candidate PAGE_NUMBER nodes after the TOC ---
        page_num_nodes = sorted(
            [
                n
                for n in doc_graph.nodes.values()
                if n.node_type == NodeType.PAGE_NUMBER
                and n.bbox is not None
                and n.bbox.page > toc_last_physical_page
                and n.text.strip().isdigit()
            ],
            key=lambda n: n.bbox.page,  # type: ignore[union-attr]
        )

        if not page_num_nodes:
            raise PageNumberNodesNotFoundError(
                f"No PAGE_NUMBER nodes found after physical page {toc_last_physical_page}. "
                "Please set doc_graph.page_offset manually before retrying:\n"
                "    doc_graph.page_offset = <N>  # e.g. 2 if cover + blank precede page 1"
            )

        # --- Derive offset from the first post-TOC page number ---
        anchor = page_num_nodes[0]
        logical = int(anchor.text.strip())
        offset = anchor.bbox.page - (logical - 1)  # type: ignore[union-attr]

        # --- Validate against a sample from the end of the document ---
        validation_nodes = page_num_nodes[-validation_sample_size:]
        mismatches = []
        for node in validation_nodes:
            expected_logical = node.bbox.page - offset + 1  # type: ignore[union-attr]
            actual_logical = int(node.text.strip())
            if actual_logical != expected_logical:
                mismatches.append(
                    f"  physical page {node.bbox.page} → printed '{node.text.strip()}' "
                    f"but offset {offset} predicts logical page {expected_logical}"
                )

        if mismatches:
            raise PageOffsetMismatchError(
                f"Page offset validation failed (offset={offset} derived from "
                f"physical page {anchor.bbox.page} / logical page {logical}).\n"
                "Conflicting nodes:\n" + "\n".join(mismatches) + "\n"
                "Please inspect the PDF and set doc_graph.page_offset manually:\n"
                "    doc_graph.page_offset = <N>"
            )

        doc_graph.page_offset = offset
        self._apply_offset_to_units(doc_graph)
        return offset

    def _apply_offset_to_units(self, doc_graph: DocumentGraph) -> None:
        """Populate pdf_page_start / pdf_page_end on every StructuralUnit
        using ``doc_graph.page_offset``. Clamps to valid page indices."""
        offset = doc_graph.page_offset
        max_page = max(doc_graph.num_pages - 1, 0)
        for unit in doc_graph.structural_units.values():
            unit.pdf_page_start = min(
                max(unit.page_start - 1 + offset, 0), max_page
            )
            if unit.page_end is not None:
                unit.pdf_page_end = min(
                    max(unit.page_end - 1 + offset, 0), max_page
                )
            else:
                unit.pdf_page_end = max_page

    def build_structural_skeleton(
        self,
        entries: List[ToCEntry],
        doc_graph: Optional[DocumentGraph] = None,
    ) -> StructuralUnit:
        """Build hierarchical structural skeleton from ToC entries.
        
        Args:
            entries: List of ToC entries
            doc_graph: Optional graph to populate with structural units
            
        Returns:
            Root structural unit
        """
        if not entries:
            # Create default root
            root = StructuralUnit(
                title="Document",
                level=0,
                page_start=0,
            )
            return root
        
        # Compute per-scheme maximum ordinal for capping page_end
        _scheme_max: Dict[str, int] = {}
        for e in entries:
            _scheme_max[e.page_scheme] = max(
                _scheme_max.get(e.page_scheme, 0), e.page_number
            )
        _global_max = max(e.page_number for e in entries) if entries else 0

        # Create root — scheme-agnostic placeholder
        root = StructuralUnit(
            title="Document",
            level=0,
            page_start=0,
            page_end=_global_max,
            page_scheme="arabic",
        )

        if doc_graph:
            doc_graph.add_structural_unit(root)
            doc_graph.structural_root = root

        # Stack for building hierarchy
        stack: List[Tuple[int, StructuralUnit]] = [(0, root)]

        for entry in entries:
            # Create structural unit
            unit = StructuralUnit(
                title=entry.title,
                level=entry.level,
                page_start=entry.page_number,
                page_start_label=entry.page_label,
                page_scheme=entry.page_scheme,
                metadata={"confidence": entry.confidence},
            )

            # Find parent (pop stack until we find appropriate level)
            while stack and stack[-1][0] >= entry.level:
                stack.pop()

            if stack:
                parent_level, parent = stack[-1]
                unit.parent_id = parent.id
                parent.child_ids.append(unit.id)

                # Set page_end for previous sibling (only within same scheme)
                if parent.child_ids:
                    prev_id = parent.child_ids[-2] if len(parent.child_ids) > 1 else None
                    if prev_id and doc_graph:
                        prev_unit = doc_graph.structural_units.get(prev_id)
                        if prev_unit and prev_unit.page_end is None:
                            if prev_unit.page_scheme == entry.page_scheme:
                                prev_unit.page_end = entry.page_number - 1
                            else:
                                # Scheme boundary: cap at scheme max
                                prev_unit.page_end = _scheme_max.get(
                                    prev_unit.page_scheme, prev_unit.page_start
                                )

            # Add to graph
            if doc_graph:
                doc_graph.add_structural_unit(unit)

            # Push to stack
            stack.append((entry.level, unit))

        # Set page_end for last units in each branch, capped per scheme
        for level, unit in stack:
            if unit.page_end is None and entries:
                unit.page_end = _scheme_max.get(unit.page_scheme, _global_max)

        return root
    
    # ------------------------------------------------------------------
    # PDF-level entry point (uses pymupdf + optional VLM)
    # ------------------------------------------------------------------

    def _extract_entries_vlm(self, fitz_page) -> List["ToCEntry"]:
        """Extract ToC entries from a fitz page image using Azure OpenAI.

        Renders *fitz_page* to a PNG and sends it to the configured VLM
        deployment.  The model returns structured JSON that is parsed into
        :class:`ToCEntry` objects — level, title, and page_number are all
        inferred by the model from visual layout.

        Args:
            fitz_page: An open ``fitz.Page`` instance.

        Returns:
            List of :class:`ToCEntry` objects parsed from the VLM response,
            or an empty list on parse failure.
        """
        pixmap = fitz_page.get_pixmap(dpi=150)
        img_b64 = base64.b64encode(pixmap.tobytes("png")).decode()

        response = self._vlm_client.chat.completions.create(
            model=self._vlm_deployment,
            messages=[
                {"role": "system", "content": _VLM_TOC_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img_b64}"},
                        },
                        {
                            "type": "text",
                            "text": "Extract all ToC entries from this page following the CRITICAL RULES.",
                        },
                    ],
                },
            ],
            temperature=0,
            max_tokens=2048,
        )
        raw = response.choices[0].message.content or ""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            warnings.warn(
                f"_extract_entries_vlm: JSON parse error — raw response: {raw[:300]}",
                stacklevel=2,
            )
            return []

        entries: List["ToCEntry"] = []
        for item in data.get("entries", []):
            level = int(item.get("level", 1))
            title_raw = str(item.get("title", "")).strip()
            if not title_raw:
                continue
            page_number_raw = item.get("page_number")
            # null page_number = group header with no destination page
            if page_number_raw is None:
                page_number: Optional[int] = None
                page_label = ""
            else:
                try:
                    page_number = int(page_number_raw)
                    page_label = str(page_number)
                except (ValueError, TypeError):
                    continue
            # Split out any leading numeric section prefix (dot required: "1. Title", not "10 Title")
            sec_match = re.match(r'^(\d+(?:\.\d+)*)\.\s+(.*)', title_raw)
            if sec_match:
                section_number = sec_match.group(1)
                title = sec_match.group(2).strip()
            else:
                section_number = ""
                title = title_raw
                # Strip leading page-number prefix that the VLM sometimes emits,
                # e.g. "10 พันธกิจ" when page_number=10 → "พันธกิจ"
                if page_number is not None:
                    prefix = str(page_number) + " "
                    if title.startswith(prefix):
                        title = title[len(prefix):].strip()
            entries.append(ToCEntry(
                title=title,
                page_number=page_number,
                page_label=page_label,
                page_scheme="arabic",
                level=level,
                section_number=section_number,
                confidence=0.9,
            ))
        return entries

    def extract_from_path(
        self,
        pdf_path: str,
        max_toc_search_pages: int = 20,
    ) -> List["ToCEntry"]:
        """Extract ToC entries directly from a PDF file path.

        Only the first *max_toc_search_pages* physical pages are converted to
        nodes.  Scanning stops as soon as the first non-ToC page is encountered
        after at least one ToC page has been found, so large PDFs are not
        penalised.  Consecutive multi-page ToC blocks are fully collected.

        Args:
            pdf_path: Path to the PDF file.
            max_toc_search_pages: Hard limit on how far into the document to
                search for a ToC.  Defaults to 20.

        Returns:
            List of :class:`ToCEntry` objects, or an empty list when no ToC
            page is detected.

        Raises:
            ImportError: When *pymupdf* is not installed.
        """
        try:
            import fitz  # pymupdf
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "pymupdf is required for extract_from_path. "
                "Install with: pip install pymupdf"
            ) from exc

        doc = fitz.open(pdf_path)
        try:
            total_pages = len(doc)
            max_page = total_pages - 1
            search_limit = min(max_toc_search_pages, total_pages)

            toc_first_physical_page = -1
            toc_last_physical_page = -1
            toc_fitz_pages: list = []   # raw fitz.Page objects for VLM
            toc_pages: List[DocumentNode] = []  # DocumentNodes for text fallback
            in_toc = False

            for page_idx in range(search_limit):
                fitz_page = doc[page_idx]
                page_node = self._fitz_page_to_node(fitz_page, page_idx)
                if self.detect_toc_page(page_node):
                    if toc_first_physical_page == -1:
                        toc_first_physical_page = page_idx
                    toc_fitz_pages.append(fitz_page)
                    toc_pages.append(page_node)
                    toc_last_physical_page = page_idx
                    in_toc = True
                elif in_toc:
                    # Continuation page: no ToC keyword but still has numbers/dots
                    # → multi-page ToC (keyword only appears on the first page).
                    page_text = page_node.get_all_text().lower()
                    nums = re.findall(r'\b\d+\b', page_text)
                    has_dots = "..." in page_text or "\u2026" in page_text
                    if len(nums) > 5 or has_dots:
                        toc_fitz_pages.append(fitz_page)
                        toc_pages.append(page_node)
                        toc_last_physical_page = page_idx
                    else:
                        break

            if not toc_pages:
                self.last_toc_first_page = None
                self.last_toc_last_page = None
                return []

            self.last_toc_first_page = toc_first_physical_page
            self.last_toc_last_page = toc_last_physical_page

            entries: List["ToCEntry"] = []
            if self._vlm_client is not None:
                for fitz_page in toc_fitz_pages:
                    entries.extend(self._extract_entries_vlm(fitz_page))
            else:
                for toc_page in toc_pages:
                    entries.extend(self.extract_entries(toc_page))

            if not entries:
                return []

            offset = self._detect_page_offset(doc, entries, toc_last_physical_page)
        finally:
            doc.close()

        # Compute physical start pages (header entries with page_number=None stay as None)
        for entry in entries:
            if entry.page_number is not None:
                entry.pdf_page_start = min(max_page, max(0, entry.page_number - 1 + offset))

        # Compute physical end pages: skip headers, look past them for next valid start
        for i, entry in enumerate(entries):
            if entry.pdf_page_start is None:
                continue  # section header with no destination page
            next_start = next(
                (e.pdf_page_start for e in entries[i + 1:] if e.pdf_page_start is not None),
                None,
            )
            entry.pdf_page_end = (
                max(entry.pdf_page_start, next_start - 1)
                if next_start is not None
                else max_page
            )

        return entries

    def _detect_page_offset(self, doc, entries: List["ToCEntry"], toc_last_physical_page: int) -> int:
        """Detect the offset between logical (printed) page numbers and physical
        0-based PDF page indices by scanning text in page-number zones.

        The offset satisfies::

            physical_index = logical_page_number - 1 + offset

        Args:
            doc: An open ``fitz.Document`` instance.
            entries: Parsed :class:`ToCEntry` list (used for expected logical pages).
            toc_last_physical_page: Physical index of the last ToC page; only
                pages strictly after this index are scanned.

        Returns:
            Detected integer offset, or ``0`` with a warning on failure.
        """
        # Collect the first few expected logical page numbers for matching
        candidate_logicals = [e.page_number for e in entries[:5] if e.page_number]
        if not candidate_logicals:
            return 0

        for phys_idx in range(toc_last_physical_page + 1, len(doc)):
            fitz_page = doc[phys_idx]
            page_h = fitz_page.rect.height
            zone_h = page_h * 0.15  # top/bottom 15% zone

            raw = fitz_page.get_text("dict")
            for block in raw.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bx1, by1, bx2, by2 = block["bbox"]
                # Only consider blocks in top or bottom zone
                in_zone = by2 <= zone_h or by1 >= (page_h - zone_h)
                if not in_zone:
                    continue
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        t = span["text"].strip()
                        if not t.isdigit():
                            continue
                        logical = int(t)
                        if logical in candidate_logicals:
                            return phys_idx - (logical - 1)

        warnings.warn(
            "_detect_page_offset: could not determine page offset from PDF text — "
            "defaulting to 0. Set page_offset manually if results look wrong.",
            stacklevel=2,
        )
        return 0

    def _fitz_page_to_node(self, fitz_page, page_idx: int) -> DocumentNode:
        """Convert a single open ``fitz.Page`` into a PAGE :class:`DocumentNode`.

        The returned node has :class:`~lsr.models.NodeType.TEXT_BLOCK` children
        with bbox and style populated from pymupdf's ``"dict"`` extraction.

        Args:
            fitz_page: An open ``fitz.Page`` instance.
            page_idx: 0-based physical page index.

        Returns:
            A :class:`DocumentNode` with ``node_type == NodeType.PAGE``.
        """
        page_node = DocumentNode(
            node_id=f"page_{page_idx}",
            node_type=NodeType.PAGE,
            text="",
            bbox=BoundingBox(
                x=0,
                y=0,
                width=fitz_page.rect.width,
                height=fitz_page.rect.height,
                page=page_idx,
            ),
        )

        raw = fitz_page.get_text("dict")
        for b_idx, block in enumerate(raw.get("blocks", [])):
            if block.get("type") != 0:  # 0 = text block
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
            r = block["bbox"]
            text_node = DocumentNode(
                node_id=f"page_{page_idx}_block_{b_idx}",
                node_type=NodeType.TEXT_BLOCK,
                text=block_text,
                bbox=BoundingBox(
                    x=r[0],
                    y=r[1],
                    width=r[2] - r[0],
                    height=r[3] - r[1],
                    page=page_idx,
                ),
                style=TextStyle(
                    font_size=first_span.get("size"),
                    is_bold=bool(first_span.get("flags", 0) & (1 << 4)),
                ),
            )
            page_node.add_child(text_node)

        return page_node

    def _pdf_to_page_nodes(self, doc) -> List[DocumentNode]:
        """Convert all pages of an open ``fitz.Document`` into DocumentNodes.

        Thin wrapper around :meth:`_fitz_page_to_node`.  Prefer calling
        :meth:`_fitz_page_to_node` directly when only a subset of pages is
        needed (e.g. inside :meth:`extract_from_path`).

        Args:
            doc: An open ``fitz.Document`` instance.

        Returns:
            One :class:`~lsr.models.DocumentNode` per PDF page, in order.
        """
        return [self._fitz_page_to_node(doc[i], i) for i in range(len(doc))]

    def extract_from_document(
        self,
        pages: List[DocumentNode],
        doc_graph: Optional[DocumentGraph] = None,
    ) -> Optional[StructuralUnit]:
        """Extract ToC and build skeleton from full document.
        
        Args:
            pages: List of page nodes
            doc_graph: Optional graph to populate
            
        Returns:
            Root structural unit, or None if no ToC found

        Raises:
            PageNumberNodesNotFoundError: When auto page-offset detection finds
                no PAGE_NUMBER nodes. Set ``doc_graph.page_offset`` manually.
            PageOffsetMismatchError: When validation of the detected offset
                fails. Set ``doc_graph.page_offset`` manually.
        """
        # Find ToC page
        toc_page = None
        toc_last_physical_page = -1
        for page in pages:
            if self.detect_toc_page(page):
                toc_page = page
                # Mark page as ToC in metadata
                page.metadata['is_toc'] = True
                if page.bbox is not None:
                    toc_last_physical_page = max(
                        toc_last_physical_page, page.bbox.page
                    )
                break
        
        if not toc_page:
            # No ToC found - create minimal skeleton
            root = StructuralUnit(
                title="Document",
                level=0,
                page_start=0,
                page_end=len(pages) - 1 if pages else 0,
            )
            if doc_graph:
                doc_graph.add_structural_unit(root)
                doc_graph.structural_root = root
            return root
        
        # Extract entries
        entries = self.extract_entries(toc_page)
        
        # Build skeleton
        root = self.build_structural_skeleton(entries, doc_graph)

        # Compute (or apply manual) page offset so that StructuralUnit
        # pdf_page_start / pdf_page_end are populated correctly.
        if doc_graph is not None:
            self.compute_page_offset(doc_graph, toc_last_physical_page)

        return root
