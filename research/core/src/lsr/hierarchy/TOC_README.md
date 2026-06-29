# ToC Extraction Pipeline

This directory contains a modular pipeline for extracting, parsing, and structuring the **Table of Contents (ToC)** from PDF documents. The pipeline is split across six focused modules, each with a single responsibility.

---

## Pipeline Overview

```
PDF
 │
 ▼
[Load]  document_loader      → List[ToCPage]   (engine-agnostic ingestion)
 │         document_loader.py
 ▼
[Step 1] ToCLocator          → List[ToCPage]
 │         toc_locator.py
 ▼
[Step 2] ToCEntryExtractor   → List[ToCEntry]
 │         toc_entry_extractor.py
 ▼
[Step 3] ToCHierarchyBuilder → StructuralUnit (root)
           toc_hierarchy_builder.py
 │
 ▼
[Util]  PageResolver         → sets pdf_page_start / pdf_page_end
           toc_page_resolver.py
```

All three steps are wired together by **`ToCPipeline`** (`toc_pipeline.py`). Shared data classes live in **`toc_models.py`**. PDF loading is centralised in **`document_loader.py`** — no `toc_*` module opens a PDF directly.

---

## Module Descriptions

### `toc_models.py` — Shared data models

Defines the data structures and utilities used throughout the pipeline.

| Symbol | Description |
|---|---|
| `ToCPage` | Hand-off object between pipeline steps. Holds `page_idx`, a `DocumentNode`, an optional `fitz_page` handle (set by `load_from_fitz`), and an optional `page_image: bytes` field containing pre-rendered PNG bytes (set when `render_images=True`). |
| `ToCEntry` | A single parsed ToC row: `title`, `page_number`, `page_label`, `page_scheme`, `level`, `section_number`, `confidence`, `pdf_page_start`, `pdf_page_end`. |
| `parse_page_label(text)` | Classifies a raw page-label string into `(scheme, ordinal)`. Recognises arabic integers (`"21"`), lower-case Roman numerals (`"iv"`), and appendix alpha labels (`"A-3"`). Returns `None` on failure. |
| `PAGE_SCHEMES` | Tuple of recognised page-numbering schemes: `"arabic"`, `"roman"`, `"alpha"`. |
| `PageOffsetError` | Base exception for page resolution failures. |
| `PageNumberNodesNotFoundError` | Raised when the graph has no PAGE_NUMBER nodes after the ToC. |
| `PageOffsetMismatchError` | Raised when multiple candidate offsets disagree. |
| `PageGapAmbiguityError` | Raised when an inter-anchor gap cannot be unambiguously interpolated. |

---

### `toc_locator.py` — Step 1: Find ToC pages

`ToCLocator` scans a pre-loaded `List[ToCPage]` (produced by `document_loader`) and returns the subset that contain the Table of Contents. The caller chooses one of seven independent methods. **No method opens a PDF file directly.**

| Method | Signature (key params) | How it works |
|---|---|---|
| `locate_by_lexicon` | `(toc_pages)` | Keyword scan of OCR text. Matches against a configurable vocabulary (default: `"table of contents"`, `"contents"`, `"สารบัญ"`, etc.). Fast and language-aware. Optional `lexicon_keyword_only=True` disables structural fallback/continuation and uses keyword hits only. |
| `locate_by_geometry` | `(toc_pages)` | Structural analysis of normalised bounding boxes from `page_node.children`: checks for low variance in right-edge (xmax) positions, a wide left–right gap (dot-leader characteristic), and a minimum block count per page. |
| `locate_by_heading_similarity` | `(toc_pages, all_pages=None, body_scan_pages=50, max_edit_distance=3)` | Compares candidate page text against heading-like lines found in `all_pages` after the ToC block using **Levenshtein edit distance** (pure Python, no extra dependencies). A page is confirmed when ≥ 30 % of its lines have a normalised edit distance below the threshold. Pass the full document page list as `all_pages` to enable body-heading validation. |
| `locate_by_vlm` | `(toc_pages)` | Sends each page's `page_image` bytes (pre-rendered PNG) to a Vision-Language Model with a binary classification prompt (`{"is_toc": true/false}`). Most accurate but slowest. Requires pages loaded with `render_images=True`. |
| `locate_by_llm_text` | `(toc_pages, confidence_threshold=0.5)` | Sends each page's OCR text (truncated to 3 000 chars) to a **text-only LLM** with a classification prompt returning `{"is_toc": bool, "confidence": float}`. Useful for modality ablation vs. `locate_by_vlm` — isolates whether visual layout is necessary. Requires a separate `llm_client`. |
| `locate_by_page_number_density` | `(toc_pages, density_threshold=0.40)` | Counts the fraction of text lines ending with a number (after optional dot leaders). A page is accepted when the ratio meets `density_threshold`. Fully language-agnostic, no LLM required. |
| `locate_by_cross_reference_validity` | `(toc_pages, total_pages, validity_threshold=0.60, monotone_tolerance=0.15)` | Extracts all integers from the page and checks two signals: (1) **validity** — fraction in `[1, total_pages]` ≥ `validity_threshold`; (2) **monotonicity** — at most `monotone_tolerance` fraction of consecutive pairs are descending. Both must pass. |

All methods use **normalised [0, 1] coordinates** already stored in each `ToCPage.page_node`'s bounding boxes.

---

### `toc_entry_extractor.py` — Step 2: Parse ToC rows

`ToCEntryExtractor` receives `List[ToCPage]` from the locator and returns a flat `List[ToCEntry]`. The caller chooses one of seven methods.

| Method | How it works |
|---|---|
| `extract_by_regex_block` | Rule-based extraction using a dot-leader / trailing-number regex pattern (`_DOT_LEADER_PATTERN`). Works on plain OCR text. |
| `extract_by_regex_merge_bbox` | Groups horizontally co-aligned text blocks by quantised y-centre (tolerance `_Y_MERGE_TOLERANCE = 0.008` in normalised coordinates), merges them left-to-right, then applies the same regex on the merged line. Robust when OCR splits a single entry across multiple bounding boxes. |
| `extract_by_regex_concat` | Concatenates OCR text lines in visual order and applies regex line-by-line. Useful as a geometry-light regex baseline. |
| `extract_by_vlm` | Encodes `toc_page.page_image` bytes as base64, sends it to the VLM with a detailed system prompt, and parses the returned structured JSON output. Requires pages loaded with `render_images=True`; falls back to `extract_by_regex_block` with a warning if `page_image` is `None`. |
| `extract_by_di_image_bbox` | Uses page image + OCR bbox context (DI-style grounding) to extract structured entries with optional field bboxes. |
| `extract_by_di_text_bbox` | Uses OCR text + OCR bbox context without page image for semi-grounded extraction. |
| `extract_by_di_text` | Uses OCR text only (no geometry grounding) for DI-style text-only baseline extraction. |

Level inference (`_infer_level_from_node`) uses three cascading strategies: numeric prefix in the title → normalised x-position → font size.

---

### `toc_hierarchy_builder.py` — Step 3: Build nested structure

`ToCHierarchyBuilder` takes the flat `List[ToCEntry]` produced by Step 2 and assembles a nested `StructuralUnit` tree.

| Method | How it works |
|---|---|
| `build_by_numeric_prefix` | Derives nesting depth from the numeric prefix in each title (`"2.3.1 Title"` → level 3). Falls back to level 1 when no prefix is present. |
| `build_by_indentation` | Clusters normalised x-positions of the bounding boxes on the ToC pages into level buckets. Works from the `page_node` children already stored in each `ToCPage`. |
| `build_by_vlm` | Serialises the entry list to JSON, optionally attaches a base64 image from `toc_pages[0].page_image`, and asks the VLM to assign a level to every entry. Returns `{"levels": [int, ...]}` which overrides the entry levels before tree assembly. Requires pages loaded with `render_images=True`. |

All three methods share `_build_unit_tree`, which uses a parent stack to nest `StructuralUnit` nodes and caps `page_end` values scheme-awaredly (e.g., roman-numeral sections stay within roman-numeral bounds).

---

### `toc_page_resolver.py` — Utility: Resolve logical → physical pages

`PageResolver` translates the logical page numbers in `ToCEntry` objects into zero-based physical PDF page indices and writes them back to `pdf_page_start` / `pdf_page_end` on each `StructuralUnit`.

Two resolution paths are available:

| Path | When to use | Methods |
|---|---|---|
| **Primary (multi-scheme)** | DocumentGraph has PAGE_NUMBER nodes | `build_physical_to_logical_map()` + `resolve_structural_units()` |
| **Legacy (single offset)** | No PAGE_NUMBER nodes; fallback | `compute_page_offset()` + `apply_offset_to_units()` |

The primary path handles documents with mixed page-numbering schemes (roman front matter, arabic body, alpha appendices). It validates Roman numeral candidates against neighbours, groups anchors into runs, and interpolates or raises `PageGapAmbiguityError` when a gap is ambiguous.

A PDF-scan helper (`detect_page_offset_from_pdf`) is also available for cases where the DocumentGraph lacks page-number information entirely; it scans the top/bottom 15 % of each post-ToC page for printed page numbers.

---

### `toc_pipeline.py` — Orchestrator

`ToCPipeline` chains all three steps and `PageResolver` into a single entry point. Method selection for each step is explicit — there is no auto-selection or fallback chaining.

```python
from lsr.hierarchy.toc_pipeline import ToCPipeline

# Rule-based (no VLM) — pipeline calls load_from_fitz internally
pipeline = ToCPipeline(
    locator_method="lexicon",           # or "geometry" | "heading_similarity" | "vlm"
                                        #    "llm_text" | "page_number_density"
                                        #    "cross_reference_validity"
    extractor_method="regex_block",     # or "regex_merge_bbox" | "regex_concat"
                                        #    "vlm" | "di_image_bbox"
                                        #    "di_text_bbox" | "di_text"
    hierarchy_method="numeric_prefix",  # or "indentation" | "vlm"
)

# Flat entry list with pdf_page_start/end set
entries = pipeline.run("path/to/document.pdf")

# Full StructuralUnit tree integrated with a DocumentGraph
from lsr.models import DocumentGraph
doc_graph = DocumentGraph(source="my_doc", num_pages=120)
root = pipeline.run_with_graph("path/to/document.pdf", doc_graph)
```

When any method is `"vlm"`, `ToCPipeline` automatically calls `load_from_fitz` with `render_images=True` so that every `ToCPage.page_image` is populated before the locator, extractor, and hierarchy builder run.

To use an alternative ingestion engine (e.g. Azure Document Intelligence), load pages manually and pass them to the locator methods directly:

```python
from lsr.document_loader import load_from_azure_di
from lsr.hierarchy.toc_locator import ToCLocator

adi_result = ...  # dict from AnalyzeResult.as_dict()
all_pages = load_from_azure_di(adi_result)

locator = ToCLocator()
toc_pages = locator.locate_by_lexicon(all_pages[:20])
```

After calling `run()` or `run_with_graph()`, the pipeline exposes `last_toc_first_page` and `last_toc_last_page` (0-based physical indices) for downstream use.

**VLM configuration** is passed via constructor arguments or environment variables:

| Constructor arg | Environment variable | Default |
|---|---|---|
| `azure_openai_endpoint` | `AZURE_OPENAI_ENDPOINT` | — |
| `azure_openai_key` | `AZURE_OPENAI_API_KEY` | — |
| `azure_openai_deployment` | `AZURE_OPENAI_DEPLOYMENT` | `"gpt-4.1"` |

**Text LLM configuration** (for `locate_by_llm_text`) uses a separate client:

| Constructor arg | Environment variable | Default |
|---|---|---|
| `azure_llm_endpoint` | `AZURE_LLM_ENDPOINT` | — |
| `azure_llm_key` | `AZURE_LLM_API_KEY` | — |
| `azure_llm_deployment` | `AZURE_LLM_DEPLOYMENT` | `"gpt-4.1"` |

---

## Valid Method Identifiers

| Step | Valid values |
|---|---|
| `locator_method` | `"lexicon"`, `"geometry"`, `"heading_similarity"`, `"vlm"`, `"llm_text"`, `"page_number_density"`, `"cross_reference_validity"` |
| `extractor_method` | `"regex_block"`, `"regex_merge_bbox"`, `"regex_concat"`, `"vlm"`, `"di_image_bbox"`, `"di_text_bbox"`, `"di_text"` |
| `hierarchy_method` | `"numeric_prefix"`, `"indentation"`, `"vlm"` |

---

## File Summary

| File | Role |
|---|---|
| `../document_loader.py` | Engine-agnostic ingestion — `load_from_fitz()`, `load_from_azure_di()` |
| `toc_models.py` | Data classes (`ToCPage`, `ToCEntry`) and `parse_page_label` |
| `toc_locator.py` | Step 1 — find ToC pages (`ToCLocator`) |
| `toc_entry_extractor.py` | Step 2 — parse ToC rows (`ToCEntryExtractor`) |
| `toc_hierarchy_builder.py` | Step 3 — build nested tree (`ToCHierarchyBuilder`) |
| `toc_page_resolver.py` | Utility — resolve logical → physical pages (`PageResolver`) |
| `toc_pipeline.py` | Orchestrator (`ToCPipeline`) |
| `toc_document_extractor.py` | Document-centric extractor (`ToCExtractor`) for callers that need the end-to-end class API |

---

## `toc_document_extractor.py`

`ToCExtractor` remains available as the low-level document extractor, but the canonical orchestration entry point for new code is `ToCPipeline`.
