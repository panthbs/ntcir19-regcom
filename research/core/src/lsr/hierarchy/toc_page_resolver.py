"""Physical ↔ logical page resolution for ToC-based structural units.

``PageResolver`` owns two parallel resolution paths:

Primary (multi-scheme)
    :meth:`build_physical_to_logical_map` + :meth:`resolve_structural_units`
    Uses PAGE_NUMBER nodes embedded in the DocumentGraph to build a precise
    mapping that handles roman-numeral prefixes, appendix alpha labels, and
    non-contiguous page numbering.

Legacy (single offset)
    :meth:`compute_page_offset` + :meth:`apply_offset_to_units`
    Falls back to a single integer offset when no PAGE_NUMBER nodes are
    available. Derived from the first post-TOC page that carries a printed
    page number.

Both paths set ``pdf_page_start`` / ``pdf_page_end`` on every
:class:`~lsr.models.StructuralUnit` in the graph.
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

from ..models import DocumentGraph, NodeType, StructuralUnit
from .toc_models import (
    ToCEntry,
    PageNumberNodesNotFoundError,
    PageOffsetMismatchError,
    PageGapAmbiguityError,
    parse_page_label,
)


class PageResolver:
    """Resolves logical ToC page numbers to physical PDF page indices.

    Parameters
    ----------
    None — all methods accept the required data as arguments so that a single
    ``PageResolver`` instance can be reused across multiple documents.
    """

    # ------------------------------------------------------------------
    # Primary multi-scheme path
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
        3. Validate Roman numeral candidates: accept only when at least one
           immediate physical neighbour is also "roman"; otherwise re-classify
           as "arabic" with a warning.
        4. Group consecutive anchors sharing the same scheme into *runs*.
        5. Within each run apply gap classification between consecutive pairs:

               gap == 0          : nothing to fill
               log_gap <= 0      : all intermediate pages inherit log_A
               log_gap == phys   : 1-to-1 interpolation
               log_gap > phys    : fill 1-to-1 (some logical pages absent)
               log_gap < phys    : ambiguous → raise PageGapAmbiguityError

        6. Physical pages after the last anchor inherit the last anchor value.

        Parameters
        ----------
        doc_graph:
            Document graph containing PAGE_NUMBER nodes.
        toc_last_physical_page:
            Physical 0-based index of the last TOC page. Only nodes whose
            ``bbox.page`` is strictly greater than this value are considered.

        Returns
        -------
        dict mapping physical page index → ``(scheme, ordinal)``.
        Pages with no mapping are absent (treat as ``None``).

        Raises
        ------
        PageNumberNodesNotFoundError
            When no parseable PAGE_NUMBER nodes exist after the TOC.
        PageGapAmbiguityError
            When a gap between two anchors is ambiguous (more physical pages
            than logical slots).
        """
        # 1. Collect anchors
        raw_anchors: List[Tuple[int, str, int]] = []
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
                f"{toc_last_physical_page}. "
                "Please set doc_graph.page_offset manually before retrying."
            )

        # Deduplicate: keep lowest ordinal per physical page
        anchors_by_page: Dict[int, Tuple[str, int]] = {}
        for phys, scheme, ordinal in raw_anchors:
            if phys not in anchors_by_page:
                anchors_by_page[phys] = (scheme, ordinal)

        sorted_anchors: List[Tuple[int, str, int]] = [
            (phys, scheme, ordinal)
            for phys, (scheme, ordinal) in sorted(anchors_by_page.items())
        ]

        # 2. Validate Roman candidates: require at least one Roman neighbour
        validated: List[Tuple[int, str, int]] = []
        for idx, (phys, scheme, ordinal) in enumerate(sorted_anchors):
            if scheme == "roman":
                prev_roman = idx > 0 and sorted_anchors[idx - 1][1] == "roman"
                next_roman = (
                    idx < len(sorted_anchors) - 1
                    and sorted_anchors[idx + 1][1] == "roman"
                )
                if not (prev_roman or next_roman):
                    warnings.warn(
                        f"build_physical_to_logical_map: isolated Roman numeral "
                        f"'{sorted_anchors[idx][2]}' (physical page {phys}) has no "
                        "Roman neighbours — reclassifying as arabic.",
                        stacklevel=2,
                    )
                    scheme = "arabic"
            validated.append((phys, scheme, ordinal))

        # 3. Group into scheme-homogeneous runs
        runs: List[List[Tuple[int, str, int]]] = []
        current_run: List[Tuple[int, str, int]] = []
        for anchor in validated:
            if current_run and anchor[1] != current_run[-1][1]:
                runs.append(current_run)
                current_run = []
            current_run.append(anchor)
        if current_run:
            runs.append(current_run)

        # 4. Fill gaps within each run
        phys_to_log: Dict[int, Tuple[str, int]] = {}
        for run in runs:
            scheme = run[0][1]
            for i, (phys_a, _, log_a) in enumerate(run):
                phys_to_log[phys_a] = (scheme, log_a)

                if i + 1 >= len(run):
                    break

                phys_b, _, log_b = run[i + 1]
                phys_gap = phys_b - phys_a - 1
                log_gap = log_b - log_a

                if phys_gap == 0:
                    continue
                if log_gap <= 0:
                    for k in range(1, phys_gap + 1):
                        phys_to_log[phys_a + k] = (scheme, log_a)
                elif log_gap >= phys_gap:
                    # 1-to-1 interpolation (or logical-only gap — fill what we can)
                    for k in range(1, phys_gap + 1):
                        phys_to_log[phys_a + k] = (scheme, log_a + k)
                else:
                    # log_gap < phys_gap → ambiguous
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

        # 5. Fill tail: pages after the last anchor inherit its value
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
        using the physical-to-logical map from
        :meth:`build_physical_to_logical_map`.

        For each unit, the first and last physical pages whose
        ``(scheme, ordinal)`` falls within ``[page_start, page_end]`` are used.
        Units whose scheme is absent from the map are left with
        ``pdf_page_start = None``.
        """
        # Build reverse map: scheme → sorted list of (ordinal, phys_page)
        scheme_phys: Dict[str, List[Tuple[int, int]]] = {}
        for phys, (scheme, ordinal) in phys_to_log.items():
            scheme_phys.setdefault(scheme, []).append((ordinal, phys))
        for lst in scheme_phys.values():
            lst.sort()

        max_page = max(doc_graph.num_pages - 1, 0)

        for unit in doc_graph.structural_units.values():
            if unit.level == 0:
                unit.pdf_page_start = 0
                unit.pdf_page_end = max_page
                continue

            entries_for_scheme = scheme_phys.get(unit.page_scheme)
            if not entries_for_scheme:
                continue  # scheme not present — leave unresolved

            page_end = (
                unit.page_end
                if unit.page_end is not None
                else entries_for_scheme[-1][0]
            )
            matching_phys = [
                phys
                for ordinal, phys in entries_for_scheme
                if unit.page_start <= ordinal <= page_end
            ]
            if matching_phys:
                unit.pdf_page_start = min(matching_phys)
                unit.pdf_page_end = max(matching_phys)

    # ------------------------------------------------------------------
    # Legacy single-offset path (fallback)
    # ------------------------------------------------------------------

    def compute_page_offset(
        self,
        doc_graph: DocumentGraph,
        toc_last_physical_page: int,
        validation_sample_size: int = 5,
    ) -> int:
        """Detect and store the single integer offset between logical ToC page
        numbers and physical 0-based PDF page indices.

        The offset satisfies::

            pdf_page_index = toc_page_number - 1 + page_offset

        If ``doc_graph.page_offset`` is already non-zero it is treated as a
        manual override  — detection is skipped and
        :meth:`apply_offset_to_units` is called immediately.

        Parameters
        ----------
        doc_graph:
            Document graph. Must contain PAGE_NUMBER nodes with ``bbox.page``
            set and ``text`` set to the printed page label.
        toc_last_physical_page:
            Physical 0-based index of the last TOC page. Only PAGE_NUMBER
            nodes strictly after this index are considered.
        validation_sample_size:
            Number of PAGE_NUMBER nodes near the *end* of the document used to
            validate the detected offset.

        Returns
        -------
        int
            The resolved ``page_offset`` (also stored on ``doc_graph``).

        Raises
        ------
        PageNumberNodesNotFoundError
            No PAGE_NUMBER nodes found after the TOC.
        PageOffsetMismatchError
            Validation nodes near the end do not agree with the detected offset.
        """
        if doc_graph.page_offset != 0:
            self.apply_offset_to_units(doc_graph)
            return doc_graph.page_offset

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

        anchor = page_num_nodes[0]
        logical = int(anchor.text.strip())
        offset = anchor.bbox.page - (logical - 1)  # type: ignore[union-attr]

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
        self.apply_offset_to_units(doc_graph)
        return offset

    def apply_offset_to_units(self, doc_graph: DocumentGraph) -> None:
        """Apply ``doc_graph.page_offset`` uniformly to every StructuralUnit.

        Sets ``pdf_page_start`` and ``pdf_page_end``, clamped to valid page
        indices ``[0, doc_graph.num_pages - 1]``.
        """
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

    # ------------------------------------------------------------------
    # PDF-level offset detection (used by ToCPipeline / ToCLocator)
    # ------------------------------------------------------------------

    def detect_page_offset_from_pdf(
        self,
        doc: "fitz.Document",  # type: ignore[name-defined]  # noqa: F821
        entries: List[ToCEntry],
        toc_last_physical_page: int,
    ) -> int:
        """Scan page-number zones of a fitz.Document to detect the offset.

        Searches the top/bottom 15 % of each page after the ToC for a digit
        string that matches one of the first five expected logical page numbers
        from *entries*.

        Parameters
        ----------
        doc:
            An open ``fitz.Document``.
        entries:
            Parsed ``ToCEntry`` list (used to derive expected logical pages).
        toc_last_physical_page:
            Physical index of the last ToC page; only pages strictly after
            this index are scanned.

        Returns
        -------
        int
            Detected offset, or ``0`` with a warning when detection fails.
        """
        candidate_logicals = [e.page_number for e in entries[:5] if e.page_number]
        if not candidate_logicals:
            return 0

        for phys_idx in range(toc_last_physical_page + 1, len(doc)):
            fitz_page = doc[phys_idx]
            page_h = fitz_page.rect.height
            zone_h = page_h * 0.15

            raw = fitz_page.get_text("dict")
            for block in raw.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bx1, by1, bx2, by2 = block["bbox"]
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
            "detect_page_offset_from_pdf: could not determine page offset — "
            "defaulting to 0. Set page_offset manually if results look wrong.",
            stacklevel=2,
        )
        return 0
