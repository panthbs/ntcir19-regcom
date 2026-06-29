"""ToC entry extractor — Step 2 of the ToC extraction pipeline.

ToCEntryExtractor receives a list of ToCPage objects (from ToCLocator) and
produces a flat list of ToCEntry objects (title + page number pairs).

Multiple methods are provided; the caller selects which one to use:

extract_by_regex_block
    Rule-based extraction using dot-leader and trailing-number patterns.
extract_by_regex_merge_bbox
    Spatially merge horizontally co-aligned text blocks into single lines,
    then apply regex on the merged lines. Works well when OCR splits a single
    ToC entry across multiple bounding boxes.
extract_by_vlm
    Send a page image to a Vision-Language Model and parse the structured JSON
    response into ToCEntry objects.
"""

from __future__ import annotations

import base64
import json
import re
import warnings
from typing import Any, List, Optional

from ..models import DocumentNode, NodeType
from .toc_models import ToCEntry, ToCPage, parse_page_label


# ---------------------------------------------------------------------------
# VLM prompt (moved from toc_extractor._VLM_TOC_SYSTEM_PROMPT)
# ---------------------------------------------------------------------------
_VLM_EXTRACTION_SYSTEM_PROMPT = """\
You are a document analysis expert that extracts table of contents (ToC) information
from document page images.

CRITICAL RULES — read carefully before producing output:
1. Extract section number and title into separate fields.
    - "section_number": only the prefix identifier (examples: "ส่วนที่ 1", "บทที่ 2", "1.1", "2", "A.1").
    - "title": only the textual title WITHOUT the section prefix.
    - If no section prefix is present, set "section_number" to "" and keep full text in "title".
    - NEVER include section prefix inside "title".
2. If two or more text fragments on the page share the same vertical position (y ± 0.01)
   they belong to the same ToC entry — combine them left-to-right into one title string.
3. Ignore decorative dots/leaders between a title and its page number.
4. The "page_number" field must be the integer page number shown on the right side of
   the ToC entry (NOT the physical page of the ToC itself).
5. Infer the nesting level from visual indentation, font size, and numbering depth:
    - level 0 is a conceptual document root and MUST NOT be used for ToC rows.
    - level 1 = top-level chapter / part / major section
    - level 2 = section under level 1
    - level 3 = subsection under level 2
    - level 4+ = deeper descendants
    - Every returned ToC row must have level >= 1.
    - If uncertain, choose the most conservative valid level based on local indentation/numbering,
      and avoid aggressive deep nesting.
6. Some ToC entries are GROUP HEADERS — they label a group of sub-entries but have no
   page number of their own. For these, set "page_number" to null (JSON null, not a string).
   Do NOT skip them — they are essential for understanding document structure.
7. Include ALL entries visible on the page, including group headers with null page_number.
8. For each entry, if geometry can be inferred, include separate normalized bboxes
     for section_number, title, and page_label (and page_number when available).
     - Coordinates must be normalized to [0,1] using this format: {"x": <float>, "y": <float>, "w": <float>, "h": <float>}.
     - If a bbox for a field is unavailable, use null for that field.

Return ONLY valid JSON — no markdown fences, no commentary — in this exact schema:
{
  "entries": [
                {
                    "level": <int>,
                    "section_number": "<string>",
                    "title": "<string>",
                    "page_number": <int or null>,
                    "section_number_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "title_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "page_label_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "page_number_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null
                },
    ...
  ]
}"""

_DI_BBOX_EXTRACTION_SYSTEM_PROMPT = """\
You extract table-of-contents entries from a page image with OCR bounding-box context.

You are given:
1) The full page image.
2) OCR line items with normalized bbox coordinates and text.

Rules:
- Use bbox/text context to recover full row ordering and title-page associations.
- Keep section_number separate from title.
- page_number is logical number shown on ToC row (int), or null for group headers.
- If a wide section banner contains the heading text and a page number appears at the far right of that same banner, attach that page number to the banner entry itself. Never emit that banner page number as a standalone numeric entry.
- Multi-column cards underneath the same banner are separate ToC entries. Do not concatenate text across different cards or columns just because they share the same section.
- Appendix cards such as "เอกสารแนบ 1", "เอกสารแนบ 2", etc. must remain separate entries. Do not merge multiple appendix cards into one long title.
- For each entry, include separate normalized bboxes for section_number, title, and page_label when available.
- If page_number bbox is available, include page_number_bbox too.
- Return every visible ToC row, including rows without page numbers.
- Output JSON only with schema:
{
    "entries": [
                {
                    "level": <int>,
                    "section_number": "<string>",
                    "title": "<string>",
                    "page_number": <int or null>,
                    "section_number_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "title_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "page_label_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "page_number_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null
                }
    ]
}
"""

_DI_TEXT_ONLY_SYSTEM_PROMPT = """\
You extract table-of-contents entries from OCR text only (no geometry grounding).

Rules:
- Recover section_number and title as separate fields.
- page_number is an integer when present; null for group headers.
- Keep original ordering of rows as closely as possible.
- If the model can infer geometry, include separate normalized bboxes for
    section_number, title, and page_label (and page_number when available).
- Output JSON only with schema:
{
    "entries": [
                {
                    "level": <int>,
                    "section_number": "<string>",
                    "title": "<string>",
                    "page_number": <int or null>,
                    "section_number_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "title_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "page_label_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null,
                    "page_number_bbox": {"x": <float>, "y": <float>, "w": <float>, "h": <float>} or null
                }
    ]
}
"""

# Pattern for dot-leader entries: handles arabic, roman, and alpha page labels
_DOT_LEADER_PATTERN = (
    r'\.{2,}[\s]*([A-Za-z]-\d+|[ivxlcdmIVXLCDM]+|\d+)$'
    r'|^([A-Za-z]-\d+|[ivxlcdmIVXLCDM]+|\d+)[\s]*\.{2,}'
)

# Synthetic heading marker sometimes present in source PDFs; not a real ToC row.
_TOC_MARKER_PATTERN = re.compile(r'^#\s*marker\s*:\s*toc\b$', re.IGNORECASE)

# Y-coordinate tolerance for merging spatially co-aligned blocks (normalised)
_Y_MERGE_TOLERANCE = 0.008
_LLM_JSON_MAX_TOKENS = 4096


class ToCEntryExtractor:
    """Extracts (title, page-number) pairs from ToC pages.

    Parameters
    ----------
    toc_keywords:
        Words to exclude when a text block is just a ToC heading (e.g. "สารบัญ").
    vlm_client:
        An initialised ``openai.OpenAI`` (or Azure-wrapped) client.
        Required only for :meth:`extract_by_vlm`.
    vlm_deployment:
        Model deployment name passed to the VLM client.
    """

    def __init__(
        self,
        toc_keywords: Optional[List[str]] = None,
        vlm_client: Optional[Any] = None,
        vlm_deployment: str = "gpt-4.1",
    ) -> None:
        self.toc_keywords = [kw.lower() for kw in (toc_keywords or [
            "table of contents", "contents", "table des matières", "สารบัญ",
        ])]
        self._vlm_client = vlm_client
        self._vlm_deployment = vlm_deployment

    # ------------------------------------------------------------------
    # Public methods (caller picks one)
    # ------------------------------------------------------------------

    def extract_by_regex_block(self, toc_page: ToCPage) -> List[ToCEntry]:
        """Extract entries using regex patterns on OCR text blocks.

        For each TEXT / TEXT_BLOCK / PARAGRAPH node in the page:
        1. Try the dot-leader pattern (``...14``, ``14...``).
        2. Fall back to a trailing integer separated by whitespace.
        3. Lines with no page number are preserved as section group headers
           (``page_number=None``) when they are non-trivial text.

        Parameters
        ----------
        toc_page:
            A ToC page produced by ToCLocator.

        Returns
        -------
        List[ToCEntry]
        """
        entries: List[ToCEntry] = []

        text_blocks = [
            node for node in toc_page.page_node.get_descendants()
            if node.node_type in (NodeType.TEXT, NodeType.TEXT_BLOCK, NodeType.PARAGRAPH)
            and node.text.strip()
        ]

        for block in text_blocks:
            text = block.text.strip()
            new_entries = self._parse_text_to_entries(text, block)
            entries.extend(new_entries)

        return entries

    def extract_by_regex_merge_bbox(self, toc_page: ToCPage) -> List[ToCEntry]:
        """Extract entries by first merging spatially co-aligned text blocks.

        OCR engines often split a single ToC row (title + dot-leader +
        page number) across several bounding boxes.  This method groups
        TEXT_BLOCK nodes that share approximately the same normalised y-centre
        coordinate (within ``_Y_MERGE_TOLERANCE``) and concatenates them
        left-to-right before applying the regex parser.

        Normalised coordinates from the DocumentNode bboxes are used
        directly, so the method is resolution-independent.

        Parameters
        ----------
        toc_page:
            A ToC page produced by ToCLocator.

        Returns
        -------
        List[ToCEntry]
        """
        text_blocks = [
            node for node in toc_page.page_node.get_descendants()
            if node.node_type in (NodeType.TEXT, NodeType.TEXT_BLOCK, NodeType.PARAGRAPH)
            and node.text.strip()
            and node.bbox is not None
        ]

        if not text_blocks:
            return self.extract_by_regex_block(toc_page)

        # Group blocks by quantised y-centre (normalised)
        rows: dict[int, list] = {}
        for block in text_blocks:
            y_centre = block.bbox.y + block.bbox.height / 2
            # Quantise to bucket; tolerance ≈ 0.008 of page height
            bucket = round(y_centre / _Y_MERGE_TOLERANCE)
            rows.setdefault(bucket, []).append(block)

        # Within each row sort left-to-right, then build a merged line
        entries: List[ToCEntry] = []
        for bucket in sorted(rows):
            row_blocks = sorted(rows[bucket], key=lambda n: n.bbox.x)
            merged_text = " ".join(b.text.strip() for b in row_blocks)
            # Use the leftmost block as the representative node for level inference
            rep_node = row_blocks[0]
            new_entries = self._parse_text_to_entries(merged_text, rep_node)
            entries.extend(new_entries)

        return entries

    def extract_by_regex_concat(self, toc_page: ToCPage, max_lines: int = 400) -> List[ToCEntry]:
        """Extract entries from concatenated OCR text (line-order only, no row geometry)."""
        lines = self._collect_text_lines(toc_page, max_lines=max_lines)
        if not lines:
            return []

        concatenated = "\n".join(lines)
        entries: List[ToCEntry] = []
        for line in concatenated.splitlines():
            text = line.strip()
            if not text:
                continue
            entries.extend(self._parse_text_to_entries(text, toc_page.page_node))
        return entries

    def extract_by_vlm(
        self,
        toc_page: ToCPage,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
    ) -> List[ToCEntry]:
        """Extract entries by sending the page image to a Vision-Language Model.

        Renders the page to a PNG at 150 dpi (requires ``toc_page.fitz_page``),
        sends the image with the extraction prompt, and parses the returned JSON.

        Parameters
        ----------
        toc_page:
            A ToC page produced by ToCLocator. Must have a non-None
            ``fitz_page`` attribute.

        Returns
        -------
        List[ToCEntry]
            Empty list on parse failure or when ``fitz_page`` is not available.

        Raises
        ------
        RuntimeError
            When no ``vlm_client`` was provided at construction time.
        """
        if self._vlm_client is None:
            raise RuntimeError(
                "extract_by_vlm requires a vlm_client. "
                "Pass azure_openai_endpoint and azure_openai_key to ToCPipeline."
            )
        if toc_page.page_image is None:
            warnings.warn(
                "extract_by_vlm: ToCPage.page_image is None — cannot send image to VLM. "
                "Load pages with render_images=True. Falling back to extract_by_regex.",
                stacklevel=2,
            )
            return self.extract_by_regex_block(toc_page)

        img_b64 = base64.b64encode(toc_page.page_image).decode()
        system_text = system_prompt or _VLM_EXTRACTION_SYSTEM_PROMPT
        user_text = user_prompt or (
            "Extract every ToC entry on this page and follow the CRITICAL RULES. "
            "For EACH entry, return THREE separate field bboxes: section_number_bbox, title_bbox, and page_label_bbox. "
            "If a distinct page number token exists, also return page_number_bbox. "
            "All bboxes must be normalized coordinates in [0,1] with x,y,w,h."
        )

        raw = self._invoke_llm_json(
            system_text=system_text,
            user_text=user_text,
            image_b64=img_b64,
        )
        data = self._load_llm_json_payload(raw, "extract_by_vlm")
        if data is None:
            return []

        return self._parse_vlm_response(data)

    def extract_by_di_image_bbox(
        self,
        toc_page: ToCPage,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        max_context_rows: int = 220,
    ) -> List[ToCEntry]:
        """Extract using whole-page image + OCR bbox context (DI-style grounding)."""
        if self._vlm_client is None:
            raise RuntimeError(
                "extract_by_di_image_bbox requires a vlm_client. "
                "Pass azure_openai_endpoint and azure_openai_key to ToCPipeline."
            )

        bbox_rows = self._collect_bbox_context_rows(toc_page, max_rows=max_context_rows)
        bbox_json = json.dumps({"rows": bbox_rows}, ensure_ascii=False)
        system_text = system_prompt or _DI_BBOX_EXTRACTION_SYSTEM_PROMPT
        user_text = user_prompt or (
            "Use the OCR bbox context to extract ToC entries. "
            "Prefer consistent row order and preserve group headers. "
            "If a section banner has a page number at the far right, attach it to the banner heading instead of returning a standalone numeric row. "
            "Treat separate cards or columns as separate entries, especially appendix cards.\n\n"
            f"OCR_BBOX_CONTEXT_JSON:\n{bbox_json}"
        )

        image_b64 = None
        if toc_page.page_image is not None:
            image_b64 = base64.b64encode(toc_page.page_image).decode()

        raw = self._invoke_llm_json(
            system_text=system_text,
            user_text=user_text,
            image_b64=image_b64,
        )
        data = self._load_llm_json_payload(raw, "extract_by_di_image_bbox")
        if data is None:
            return []
        return self._parse_vlm_response(data)

    def extract_by_di_text_bbox(
        self,
        toc_page: ToCPage,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        max_lines: int = 260,
        max_context_rows: int = 220,
    ) -> List[ToCEntry]:
        """Extract using OCR text and OCR bbox context without page image."""
        if self._vlm_client is None:
            raise RuntimeError(
                "extract_by_di_text_bbox requires a vlm_client. "
                "Pass azure_openai_endpoint and azure_openai_key to ToCPipeline."
            )

        lines = self._collect_text_lines(toc_page, max_lines=max_lines)
        bbox_rows = self._collect_bbox_context_rows(toc_page, max_rows=max_context_rows)
        ocr_text = "\n".join(lines)
        bbox_json = json.dumps({"rows": bbox_rows}, ensure_ascii=False)
        system_text = system_prompt or _DI_BBOX_EXTRACTION_SYSTEM_PROMPT
        user_text = user_prompt or (
            "Extract ToC entries from OCR text and OCR bbox context only (no page image). "
            "Preserve row order and include group headers. "
            "If a section banner has a page number at the far right, attach it to the banner heading instead of returning a standalone numeric row. "
            "Treat separate cards or columns as separate entries, especially appendix cards.\n\n"
            f"OCR_TEXT:\n{ocr_text}\n\n"
            f"OCR_BBOX_CONTEXT_JSON:\n{bbox_json}"
        )

        raw = self._invoke_llm_json(
            system_text=system_text,
            user_text=user_text,
            image_b64=None,
        )
        data = self._load_llm_json_payload(raw, "extract_by_di_text_bbox")
        if data is None:
            return []
        return self._parse_vlm_response(data)

    def extract_by_di_text(
        self,
        toc_page: ToCPage,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        max_lines: int = 260,
    ) -> List[ToCEntry]:
        """Extract using OCR text only (DI-style baseline without geometry grounding)."""
        if self._vlm_client is None:
            raise RuntimeError(
                "extract_by_di_text requires a vlm_client. "
                "Pass azure_openai_endpoint and azure_openai_key to ToCPipeline."
            )

        lines = self._collect_text_lines(toc_page, max_lines=max_lines)
        ocr_text = "\n".join(lines)
        system_text = system_prompt or _DI_TEXT_ONLY_SYSTEM_PROMPT
        user_text = user_prompt or (
            "Extract ToC entries from OCR text only. "
            "Rows may include dot leaders and group headers.\n\n"
            f"OCR_TEXT:\n{ocr_text}"
        )

        raw = self._invoke_llm_json(
            system_text=system_text,
            user_text=user_text,
            image_b64=None,
        )
        data = self._load_llm_json_payload(raw, "extract_by_di_text")
        if data is None:
            return []
        return self._parse_vlm_response(data)

    def _normalize_optional_bbox(self, value: Any) -> Optional[dict[str, float]]:
        """Validate and normalize optional bbox payloads from model responses."""
        if not isinstance(value, dict):
            return None
        try:
            x = float(value["x"])
            y = float(value["y"])
            w = float(value["w"])
            h = float(value["h"])
        except (KeyError, TypeError, ValueError):
            return None
        return {"x": x, "y": y, "w": w, "h": h}

    def _split_section_and_title(self, section_raw: str, title_raw: str) -> tuple[str, str]:
        """Normalise section/title split with robust fallback patterns.

        Priority:
        1) Respect provided section_number when present.
        2) Infer from title using Thai and numeric prefix patterns.
        """
        section = str(section_raw or "").strip()
        title = str(title_raw or "").strip()

        if section:
            if title.lower().startswith(section.lower()):
                title = title[len(section):].strip(" .:-\t")
            return section, title

        patterns = [
            r'^(ส่วนที่\s*\d+(?:\.\d+)*)\s+(.*)$',
            r'^((?:บทที่|หมวดที่|ภาคที่)\s*\d+(?:\.\d+)*)\s+(.*)$',
            r'^([A-Za-z]?\d+(?:\.\d+)*)(?:[\.)])?\s+(.*)$',
        ]
        for p in patterns:
            m = re.match(p, title)
            if m:
                sec = m.group(1).strip()
                ttl = m.group(2).strip()
                if ttl:
                    return sec, ttl

        return "", title

    def _extract_response_text(self, response: Any) -> str:
        """Extract text payload from Responses API objects robustly."""
        output_text = getattr(response, "output_text", None)
        if isinstance(output_text, str) and output_text.strip():
            return output_text

        chunks: List[str] = []
        for out in getattr(response, "output", []) or []:
            for content in getattr(out, "content", []) or []:
                text = getattr(content, "text", None)
                if isinstance(text, str) and text:
                    chunks.append(text)

        return "\n".join(chunks).strip()

    def _strip_json_fences(self, raw: str) -> str:
        """Remove optional markdown code fences around model-emitted JSON."""
        cleaned = str(raw or "").strip()
        if not cleaned.startswith("```"):
            return cleaned

        cleaned = re.sub(r"^\s*```(?:json)?\s*", "", cleaned, count=1, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```\s*$", "", cleaned, count=1)
        return cleaned.strip()

    def _salvage_entries_payload(self, raw: str) -> Optional[dict[str, Any]]:
        """Recover complete entry objects from a truncated {"entries": [...]} payload."""
        entries_idx = raw.find('"entries"')
        if entries_idx < 0:
            return None

        array_start = raw.find("[", entries_idx)
        if array_start < 0:
            return None

        items: List[dict[str, Any]] = []
        in_string = False
        escape = False
        brace_depth = 0
        obj_start: Optional[int] = None

        for idx in range(array_start + 1, len(raw)):
            ch = raw[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
                continue
            if ch == "{":
                if brace_depth == 0:
                    obj_start = idx
                brace_depth += 1
                continue
            if ch == "}" and brace_depth > 0:
                brace_depth -= 1
                if brace_depth == 0 and obj_start is not None:
                    snippet = raw[obj_start:idx + 1]
                    try:
                        item = json.loads(snippet)
                    except json.JSONDecodeError:
                        obj_start = None
                        continue
                    if isinstance(item, dict):
                        items.append(item)
                    obj_start = None
                continue
            if ch == "]" and brace_depth == 0:
                break

        if not items:
            return None
        return {"entries": items}

    def _load_llm_json_payload(self, raw: str, warning_context: str) -> Optional[dict[str, Any]]:
        """Parse model JSON robustly, tolerating fences and partial trailing output."""
        cleaned = self._strip_json_fences(raw)
        decoder = json.JSONDecoder()
        candidates: List[str] = [cleaned]

        json_start = cleaned.find("{")
        if json_start > 0:
            candidates.append(cleaned[json_start:])

        for candidate in candidates:
            if not candidate:
                continue
            try:
                data = json.loads(candidate)
            except json.JSONDecodeError:
                try:
                    data, _ = decoder.raw_decode(candidate)
                except json.JSONDecodeError:
                    continue
            if isinstance(data, dict):
                return data

        salvaged = self._salvage_entries_payload(cleaned)
        if salvaged is not None:
            warnings.warn(
                f"{warning_context}: salvaged {len(salvaged.get('entries', []))} entries from partial JSON response.",
                stacklevel=2,
            )
            return salvaged

        warnings.warn(
            f"{warning_context}: JSON parse error — raw response: {cleaned[:300]}",
            stacklevel=2,
        )
        return None

    def _invoke_llm_json(
        self,
        system_text: str,
        user_text: str,
        image_b64: str | None,
    ) -> str:
        """Call LLM with optional image and return raw text output."""
        try:
            user_content: List[dict[str, Any]] = []
            if image_b64:
                user_content.append(
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_b64}",
                    }
                )
            user_content.append({"type": "input_text", "text": user_text})
            response = self._vlm_client.responses.create(
                model=self._vlm_deployment,
                max_output_tokens=_LLM_JSON_MAX_TOKENS,
                input=[
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": system_text}],
                    },
                    {"role": "user", "content": user_content},
                ],
            )
            return self._extract_response_text(response)
        except Exception as exc:
            warnings.warn(
                f"_invoke_llm_json: responses API failed with {type(exc).__name__}; falling back to chat completions.",
                stacklevel=2,
            )
            chat_content: Any
            if image_b64:
                chat_content = [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                    {"type": "text", "text": user_text},
                ]
            else:
                chat_content = user_text

            response = self._vlm_client.chat.completions.create(
                model=self._vlm_deployment,
                messages=[
                    {"role": "system", "content": system_text},
                    {"role": "user", "content": chat_content},
                ],
                temperature=0,
                max_completion_tokens=_LLM_JSON_MAX_TOKENS,
            )
            return response.choices[0].message.content or ""

    def _collect_bbox_context_rows(
        self,
        toc_page: ToCPage,
        max_rows: int,
    ) -> List[dict[str, Any]]:
        """Collect OCR rows with normalized bbox coordinates for grounded prompts."""
        out: List[dict[str, Any]] = []
        nodes = [
            n for n in toc_page.page_node.get_descendants()
            if n.node_type in (NodeType.TEXT, NodeType.TEXT_BLOCK, NodeType.PARAGRAPH)
            and n.text.strip()
            and n.bbox is not None
        ]
        nodes = sorted(nodes, key=lambda n: (n.bbox.y, n.bbox.x))[:max_rows]
        for idx, n in enumerate(nodes, start=1):
            out.append(
                {
                    "row_id": idx,
                    "text": n.text.strip(),
                    "bbox": {
                        "x": round(float(n.bbox.x), 5),
                        "y": round(float(n.bbox.y), 5),
                        "w": round(float(n.bbox.width), 5),
                        "h": round(float(n.bbox.height), 5),
                    },
                    "confidence": getattr(n, "confidence", None),
                }
            )
        return out

    def _collect_text_lines(
        self,
        toc_page: ToCPage,
        max_lines: int,
    ) -> List[str]:
        """Collect OCR text lines in visual order for text-only prompts."""
        nodes = [
            n for n in toc_page.page_node.get_descendants()
            if n.node_type in (NodeType.TEXT, NodeType.TEXT_BLOCK, NodeType.PARAGRAPH)
            and n.text.strip()
        ]

        def _sort_key(n: DocumentNode) -> tuple[float, float]:
            if n.bbox is None:
                return (10**9, 10**9)
            return (n.bbox.y, n.bbox.x)

        nodes = sorted(nodes, key=_sort_key)[:max_lines]
        return [n.text.strip() for n in nodes]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _parse_text_to_entries(
        self,
        text: str,
        node: DocumentNode,
    ) -> List[ToCEntry]:
        """Parse a single text string into zero or more ToCEntry objects."""
        entries: List[ToCEntry] = []
        text_norm = re.sub(r'\s+', ' ', text).strip()
        if self._is_noise_marker_text(text_norm):
            return entries
        page_match = re.search(_DOT_LEADER_PATTERN, text)

        if page_match:
            raw_label = next((g for g in page_match.groups() if g), None)
            if raw_label is None:
                return entries
            raw_label = raw_label.strip()
            title = re.sub(_DOT_LEADER_PATTERN, '', text)
            title = re.sub(r'\.{2,}', '', title).strip()
        else:
            space_match = re.search(r'^(.+)\s(\d{1,4})\s*$', text_norm)
            if space_match and len(space_match.group(1).strip()) > 2:
                raw_label = space_match.group(2)
                title = space_match.group(1).strip()
            else:
                # No page number — include as section group header
                if (
                    len(text_norm) > 4
                    and not text_norm.isdigit()
                    and text_norm.lower() not in self.toc_keywords
                ):
                    level = self._infer_level_from_node(text_norm, node)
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
                        confidence=getattr(node, 'confidence', 1.0),
                    ))
                return entries

        if not title:
            return entries

        parsed = parse_page_label(raw_label)
        if parsed is None:
            warnings.warn(
                f"ToCEntryExtractor: unrecognised page label {raw_label!r} — skipping.",
                stacklevel=3,
            )
            return entries

        page_scheme, page_num = parsed

        sec_match = re.match(r'^(\d+(?:\.\d+)*)\.?\s+(.*)', title)
        if sec_match:
            section_number = sec_match.group(1)
            title = sec_match.group(2).strip()
        else:
            section_number = ""

        level = self._infer_level_from_node(text, node)

        entries.append(ToCEntry(
            title=title,
            page_number=page_num,
            page_label=raw_label,
            page_scheme=page_scheme,
            level=level,
            section_number=section_number,
            confidence=getattr(node, 'confidence', 1.0),
        ))
        return entries

    def _infer_level_from_node(self, text: str, node: DocumentNode) -> int:
        """Infer hierarchy level; used by regex and bbox-merging methods.

        Strategy 1: numeric prefix depth ("1.2.3" → level 3).
        Strategy 2: normalised x-position indentation buckets.
        Strategy 3: font size buckets.
        Default: 1.
        """
        # Strategy 1 — numeric prefix
        num_match = re.match(r'^(\d+(?:\.\d+)*)\s', text)
        if num_match:
            return num_match.group(1).count('.') + 1

        # Strategy 2 — normalised x-position (coordinates already in [0,1])
        if node.bbox:
            x = node.bbox.x
            if x < 0.10:
                return 1
            elif x < 0.15:
                return 2
            elif x < 0.20:
                return 3
            else:
                return 4

        # Strategy 3 — font size
        if node.style and node.style.font_size:
            fs = node.style.font_size
            if fs > 14:
                return 1
            elif fs > 12:
                return 2
            else:
                return 3

        return 1

    def _parse_vlm_response(self, data: dict) -> List[ToCEntry]:
        """Convert the parsed VLM JSON response into ToCEntry objects."""
        entries: List[ToCEntry] = []
        for item in data.get("entries", []):
            level_raw = item.get("level", 1)
            try:
                level = int(level_raw)
            except (TypeError, ValueError):
                level = 1
            if level < 1:
                # Level 0 is reserved for conceptual document root, not ToC rows.
                level = 1
            title_raw = str(item.get("title", "")).strip()
            section_raw = str(item.get("section_number", "") or "").strip()
            if not title_raw and not section_raw:
                continue
            if self._is_noise_marker_text(title_raw) or self._is_noise_marker_text(section_raw):
                continue

            page_number_raw = item.get("page_number")
            if page_number_raw is None:
                page_number: Optional[int] = None
                page_label = ""
            else:
                try:
                    page_number = int(page_number_raw)
                    page_label = str(page_number)
                except (ValueError, TypeError):
                    continue

            title_candidate = title_raw
            # Strip leading page-number prefix the VLM sometimes emits
            if page_number is not None:
                prefix = str(page_number) + " "
                if title_candidate.startswith(prefix):
                    title_candidate = title_candidate[len(prefix):].strip()

            section_number, title = self._split_section_and_title(section_raw, title_candidate)
            if not title and section_number:
                # Avoid losing content if model returned only one field unexpectedly.
                title = section_number
                section_number = ""
            if self._is_noise_marker_text(title) and not section_number:
                continue

            entries.append(ToCEntry(
                title=title,
                page_number=page_number,
                page_label=page_label,
                page_scheme="arabic",
                level=level,
                section_number=section_number,
                confidence=0.9,
                section_number_bbox=self._normalize_optional_bbox(item.get("section_number_bbox")),
                title_bbox=self._normalize_optional_bbox(item.get("title_bbox")),
                page_label_bbox=self._normalize_optional_bbox(item.get("page_label_bbox")),
                page_number_bbox=self._normalize_optional_bbox(item.get("page_number_bbox")),
            ))
        return self._repair_numeric_banner_page_entries(entries)

    def _is_numeric_only_page_entry(self, entry: ToCEntry) -> bool:
        title = re.sub(r'\s+', ' ', entry.title).strip()
        return bool(
            entry.page_number is not None
            and not entry.section_number
            and title == str(entry.page_number)
        )

    def _repair_numeric_banner_page_entries(self, entries: List[ToCEntry]) -> List[ToCEntry]:
        """Attach stray numeric page entries to the preceding page-less banner/header."""
        repaired: List[ToCEntry] = []
        for entry in entries:
            if (
                repaired
                and self._is_numeric_only_page_entry(entry)
                and repaired[-1].page_number is None
                and bool(repaired[-1].title.strip())
                and entry.level >= repaired[-1].level
            ):
                prev = repaired[-1]
                prev.page_number = entry.page_number
                prev.page_label = entry.page_label or str(entry.page_number)
                if prev.page_number_bbox is None:
                    prev.page_number_bbox = (
                        entry.page_number_bbox
                        or entry.page_label_bbox
                        or entry.title_bbox
                    )
                if prev.page_label_bbox is None:
                    prev.page_label_bbox = (
                        entry.page_label_bbox
                        or entry.page_number_bbox
                        or entry.title_bbox
                    )
                continue

            repaired.append(entry)
        return repaired

    def _is_noise_marker_text(self, text: str) -> bool:
        """Return True when text is a synthetic marker, not an actual ToC entry."""
        t = re.sub(r'\s+', ' ', str(text or '')).strip()
        return bool(_TOC_MARKER_PATTERN.fullmatch(t))
