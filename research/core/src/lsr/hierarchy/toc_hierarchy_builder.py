"""ToC hierarchy builder — Step 3 of the ToC extraction pipeline.

ToCHierarchyBuilder receives a flat list of ToCEntry objects (from
ToCEntryExtractor) and produces a nested StructuralUnit tree that represents
the chapter → section → subsection hierarchy of the document.

Three independent methods are provided; the caller selects which one to use:

build_by_numeric_prefix
    Derive hierarchy levels purely from the numeric prefix in each entry
    title ("1.2.3 Title" → level 3). Falls back to level 1 when no prefix.
build_by_indentation
    Derive levels from normalised x-position and font size of the OCR bounding
    boxes on the ToC pages. Requires ToCPage objects.
build_by_vlm
    Send the flat entry list and a page image to a VLM and ask it to assign
    hierarchy levels. The VLM output is used to override the level field of
    each ToCEntry before the tree is assembled.
"""

from __future__ import annotations

import base64
import json
import re
import warnings
from typing import Any, Dict, List, Optional, Tuple

from ..models import DocumentGraph, StructuralUnit
from .toc_models import ToCEntry, ToCPage


# ---------------------------------------------------------------------------
# VLM prompt for hierarchy assignment
# ---------------------------------------------------------------------------
_VLM_HIERARCHY_SYSTEM_PROMPT = """\
You are a document structure expert. You will be given a list of ToC entries
extracted from a document, plus optionally a page image of the ToC.

Your task is to assign a hierarchy level to each entry:
  level 1 = top-level chapter or major section
  level 2 = subsection
  level 3 = sub-subsection
  level 4+ = deeper nesting (rare)

GROUP HEADERS (entries with no page number) should receive the level that
corresponds to their position in the visual hierarchy.

Return ONLY valid JSON — no markdown, no commentary — in this schema:
{
  "levels": [<int>, <int>, ...]
}
The list must have exactly the same length as the input entries list.
"""


class ToCHierarchyBuilder:
    """Builds a hierarchical StructuralUnit tree from flat ToCEntry lists.

    Parameters
    ----------
    vlm_client:
        An initialised ``openai.OpenAI`` (or Azure-wrapped) client.
        Required only for :meth:`build_by_vlm`.
    vlm_deployment:
        Model deployment name passed to the VLM client.
    """

    def __init__(
        self,
        vlm_client: Optional[Any] = None,
        vlm_deployment: str = "gpt-4.1",
    ) -> None:
        self._vlm_client = vlm_client
        self._vlm_deployment = vlm_deployment

    # ------------------------------------------------------------------
    # Public methods (caller picks one)
    # ------------------------------------------------------------------

    def build_by_numeric_prefix(
        self,
        entries: List[ToCEntry],
        doc_graph: Optional[DocumentGraph] = None,
    ) -> StructuralUnit:
        """Build hierarchy using the numeric prefix depth of each entry title.

        Examples
        --------
        ``"1 Introduction"``       → level 1
        ``"1.2 Background"``       → level 2
        ``"1.2.3 Details"``        → level 3
        ``"Conclusion"`` (no num)  → level 1

        Entries produced by ToCEntryExtractor already have their section
        prefix split into the ``section_number`` field; the level is re-derived
        here from that field for consistency.

        Parameters
        ----------
        entries:
            Flat list of ToCEntry objects.
        doc_graph:
            When provided, StructuralUnit objects are registered into the graph
            and ``doc_graph.structural_root`` is set.

        Returns
        -------
        StructuralUnit
            The root of the generated tree.
        """
        levels = self._levels_from_numeric_prefix(entries)
        return self._build_unit_tree(entries, levels, doc_graph)

    def build_by_indentation(
        self,
        entries: List[ToCEntry],
        toc_pages: List[ToCPage],
        doc_graph: Optional[DocumentGraph] = None,
    ) -> StructuralUnit:
        """Build hierarchy using bbox x-position and font size from ToC pages.

        The method collects all TEXT_BLOCK nodes from the supplied ToC pages,
        sorts their normalised x-positions, and derives level thresholds by
        clustering the x values into buckets.  Font size is used as a
        tiebreaker.

        When no ToC page bboxes are available (e.g. nodes lack bbox), the
        method falls back to :meth:`build_by_numeric_prefix`.

        Parameters
        ----------
        entries:
            Flat list of ToCEntry objects.
        toc_pages:
            ToC pages produced by ToCLocator (carry page_node with bbox data).
        doc_graph:
            Optional DocumentGraph to populate.

        Returns
        -------
        StructuralUnit
        """
        levels = self._levels_from_indentation(entries, toc_pages)
        return self._build_unit_tree(entries, levels, doc_graph)

    def build_by_vlm(
        self,
        entries: List[ToCEntry],
        toc_pages: List[ToCPage],
        doc_graph: Optional[DocumentGraph] = None,
    ) -> StructuralUnit:
        """Build hierarchy by asking a VLM to assign levels.

        Sends the list of entry titles and, optionally, the first ToC page
        image to the VLM.  The returned level assignments override the
        ``level`` field of each entry before the tree is assembled.

        Parameters
        ----------
        entries:
            Flat list of ToCEntry objects.
        toc_pages:
            ToC pages produced by ToCLocator. The first page's image is sent
            to the VLM when ``fitz_page`` is available.
        doc_graph:
            Optional DocumentGraph to populate.

        Returns
        -------
        StructuralUnit

        Raises
        ------
        RuntimeError
            When no vlm_client was provided at construction time.
        """
        if self._vlm_client is None:
            raise RuntimeError(
                "build_by_vlm requires a vlm_client. "
                "Pass azure_openai_endpoint and azure_openai_key to ToCPipeline."
            )

        levels = self._levels_from_vlm(entries, toc_pages)
        return self._build_unit_tree(entries, levels, doc_graph)

    # ------------------------------------------------------------------
    # Level-inference strategies
    # ------------------------------------------------------------------

    def _levels_from_numeric_prefix(self, entries: List[ToCEntry]) -> List[int]:
        """Derive a level for every entry from its section_number field."""
        levels: List[int] = []
        for entry in entries:
            if entry.section_number:
                level = entry.section_number.count('.') + 1
            else:
                # Try from entry title directly
                num_match = re.match(r'^(\d+(?:\.\d+)*)\s', entry.title)
                level = num_match.group(1).count('.') + 1 if num_match else 1
            levels.append(level)
        return levels

    def _levels_from_indentation(
        self,
        entries: List[ToCEntry],
        toc_pages: List[ToCPage],
    ) -> List[int]:
        """Derive levels from normalised x-position and font-size of OCR blocks.

        Algorithm
        ---------
        1. Collect all TEXT_BLOCK nodes from toc_pages; extract (x, font_size)
           pairs for those whose text appears in an entry title.
        2. Deduplicate x values and sort; assign levels by rank.
        3. Fall back to numeric-prefix levels for entries with no matching node.
        """
        from ..models import NodeType

        # Build lookup: normalised title → (x, font_size)
        title_to_geom: Dict[str, Tuple[float, float]] = {}
        for toc_page in toc_pages:
            for node in toc_page.page_node.get_descendants():
                if node.node_type not in (
                    NodeType.TEXT, NodeType.TEXT_BLOCK, NodeType.PARAGRAPH
                ):
                    continue
                if node.bbox is None:
                    continue
                fs = (node.style.font_size or 12.0) if node.style else 12.0
                key = node.text.strip().lower()
                if key and key not in title_to_geom:
                    title_to_geom[key] = (node.bbox.x, fs)

        if not title_to_geom:
            return self._levels_from_numeric_prefix(entries)

        # Collect x positions and derive buckets
        all_x = sorted(set(x for x, _ in title_to_geom.values()))

        def _x_to_level(x: float) -> int:
            # Find rank of x in the sorted unique list, then clamp to 1-4
            rank = next((i for i, v in enumerate(all_x) if abs(v - x) < 0.005), 0)
            return min(rank + 1, 4)

        # Fall-back levels from numeric prefix
        prefix_levels = self._levels_from_numeric_prefix(entries)

        levels: List[int] = []
        for i, entry in enumerate(entries):
            key = entry.title.lower()
            if key in title_to_geom:
                x, fs = title_to_geom[key]
                level = _x_to_level(x)
            else:
                # Fuzzy match: find the closest key by partial containment
                match_key = next(
                    (k for k in title_to_geom if entry.title[:10].lower() in k),
                    None,
                )
                if match_key:
                    x, fs = title_to_geom[match_key]
                    level = _x_to_level(x)
                else:
                    level = prefix_levels[i]
            levels.append(level)

        return levels

    def _levels_from_vlm(
        self,
        entries: List[ToCEntry],
        toc_pages: List[ToCPage],
    ) -> List[int]:
        """Ask the VLM to assign levels and return the list."""
        entry_dicts = [
            {
                "title": e.title,
                "section_number": e.section_number,
                "page_number": e.page_number,
            }
            for e in entries
        ]

        # Build message content — include image if available
        content: list = [
            {
                "type": "text",
                "text": (
                    "Assign a hierarchy level to each entry in this ToC.\n"
                    f"Entries (JSON):\n{json.dumps(entry_dicts, ensure_ascii=False)}"
                ),
            }
        ]

        first_page = next((p for p in toc_pages if p.page_image is not None), None)
        if first_page is not None:
            img_b64 = base64.b64encode(first_page.page_image).decode()
            content.insert(0, {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{img_b64}"},
            })

        response = self._vlm_client.chat.completions.create(
            model=self._vlm_deployment,
            messages=[
                {"role": "system", "content": _VLM_HIERARCHY_SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
            temperature=0,
            max_completion_tokens=512,
        )
        raw = response.choices[0].message.content or ""
        try:
            data = json.loads(raw)
            vlm_levels = [int(lv) for lv in data.get("levels", [])]
        except (json.JSONDecodeError, ValueError, TypeError):
            warnings.warn(
                f"build_by_vlm: failed to parse VLM level response ({raw[:200]}) "
                "— falling back to numeric prefix.",
                stacklevel=3,
            )
            return self._levels_from_numeric_prefix(entries)

        if len(vlm_levels) != len(entries):
            warnings.warn(
                f"build_by_vlm: VLM returned {len(vlm_levels)} levels for "
                f"{len(entries)} entries — falling back to numeric prefix.",
                stacklevel=3,
            )
            return self._levels_from_numeric_prefix(entries)

        return vlm_levels

    # ------------------------------------------------------------------
    # Shared tree-assembly logic
    # ------------------------------------------------------------------

    def _build_unit_tree(
        self,
        entries: List[ToCEntry],
        levels: List[int],
        doc_graph: Optional[DocumentGraph],
    ) -> StructuralUnit:
        """Assemble a StructuralUnit tree given entries and pre-computed levels.

        Parameters
        ----------
        entries:
            Flat entry list.
        levels:
            A level integer for every entry (same order, same length).
        doc_graph:
            Optional graph; when provided, units are registered and
            ``doc_graph.structural_root`` is set.

        Returns
        -------
        StructuralUnit
            Root (level 0) of the document tree.
        """
        if not entries:
            root = StructuralUnit(title="Document", level=0, page_start=0)
            if doc_graph:
                doc_graph.add_structural_unit(root)
                doc_graph.structural_root = root
            return root

        # Per-scheme maximum ordinal for capping page_end
        _scheme_max: Dict[str, int] = {}
        for e in entries:
            if e.page_number is not None:
                _scheme_max[e.page_scheme] = max(
                    _scheme_max.get(e.page_scheme, 0), e.page_number
                )
        _global_max = max(
            (e.page_number for e in entries if e.page_number is not None),
            default=0,
        )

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

        stack: List[Tuple[int, StructuralUnit]] = [(0, root)]

        for entry, level in zip(entries, levels):
            unit = StructuralUnit(
                title=entry.title,
                level=level,
                page_start=entry.page_number,
                page_start_label=entry.page_label,
                page_scheme=entry.page_scheme,
                metadata={"confidence": entry.confidence},
            )

            # Pop stack to find the correct parent
            while stack and stack[-1][0] >= level:
                stack.pop()

            if stack:
                _, parent = stack[-1]
                unit.parent_id = parent.id
                parent.child_ids.append(unit.id)

                # Set page_end for the previous sibling
                if len(parent.child_ids) > 1:
                    prev_id = parent.child_ids[-2]
                    if doc_graph:
                        prev_unit = doc_graph.structural_units.get(prev_id)
                        if prev_unit and prev_unit.page_end is None:
                            if (
                                prev_unit.page_scheme == entry.page_scheme
                                and entry.page_number is not None
                            ):
                                prev_unit.page_end = entry.page_number - 1
                            else:
                                prev_unit.page_end = _scheme_max.get(
                                    prev_unit.page_scheme, prev_unit.page_start or 0
                                )

            if doc_graph:
                doc_graph.add_structural_unit(unit)

            stack.append((level, unit))

        # Cap page_end for all open branches
        for _, unit in stack:
            if unit.page_end is None and entries:
                unit.page_end = _scheme_max.get(unit.page_scheme, _global_max)

        return root
