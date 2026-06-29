"""ToCPipeline — orchestrator for the three-step ToC extraction pipeline.

Chains ToCLocator → ToCEntryExtractor → ToCHierarchyBuilder → PageResolver.

The caller specifies which method to use at each step via constructor
parameters.  A single ``vlm_client`` is built from the supplied credentials
(or environment variables) and injected into each sub-class so that VLM
calls share the same connection.

Usage example
-------------
>>> from lsr.hierarchy.toc_pipeline import ToCPipeline
>>> pipeline = ToCPipeline(
...     locator_method="lexicon",
...     extractor_method="regex_block",
...     hierarchy_method="numeric_prefix",
... )
>>> entries = pipeline.run("path/to/document.pdf")
>>> # entries is a List[ToCEntry] with pdf_page_start/end populated

>>> # With VLM methods:
>>> pipeline_vlm = ToCPipeline(
...     locator_method="vlm",
...     extractor_method="vlm",
...     hierarchy_method="vlm",
...     azure_openai_endpoint="https://...",
...     azure_openai_key="sk-...",
... )

>>> # With a DocumentGraph for full StructuralUnit tree:
>>> from lsr.models import DocumentGraph
>>> doc_graph = DocumentGraph(source="my_doc", num_pages=120)
>>> root = pipeline.run_with_graph("path/to/document.pdf", doc_graph)
"""

from __future__ import annotations

import os
import warnings
from typing import Any, List, Optional

from ..models import DocumentGraph, StructuralUnit
from .toc_entry_extractor import ToCEntryExtractor
from .toc_hierarchy_builder import ToCHierarchyBuilder
from .toc_locator import ToCLocator
from .toc_models import ToCEntry, ToCPage
from .toc_page_resolver import PageResolver
from ..document_loader import load_from_azure_di, load_from_fitz

# Valid method identifiers for each step
_LOCATOR_METHODS = {
    "lexicon",
    "geometry",
    "heading_similarity",
    "vlm",
    "llm_text",
    "page_number_density",
    "cross_reference_validity",
}
_EXTRACTOR_METHODS = {
    "regex_block",
    "regex_merge_bbox",
    "regex_concat",
    "vlm",
    "di_image_bbox",
    "di_text_bbox",
    "di_text",
}
_HIERARCHY_METHODS = {"numeric_prefix", "indentation", "vlm"}
_DOCUMENT_LOADER_METHODS = {"auto", "fitz", "azure_di"}


class ToCPipeline:
    """Configurable orchestrator for the ToC extraction pipeline.

    Parameters
    ----------
    locator_method:
        Which ToCLocator method to use. One of:
        ``"lexicon"`` (default), ``"geometry"``, ``"heading_similarity"``,
        ``"vlm"``, ``"llm_text"``, ``"page_number_density"``,
        ``"cross_reference_validity"``.
    extractor_method:
        Which ToCEntryExtractor method to use. One of:
        ``"regex_block"`` (default), ``"regex_merge_bbox"``,
        ``"regex_concat"``, ``"vlm"``, ``"di_image_bbox"``,
        ``"di_text_bbox"``, ``"di_text"``.
    hierarchy_method:
        Which ToCHierarchyBuilder method to use. One of:
        ``"numeric_prefix"`` (default), ``"indentation"``, ``"vlm"``.
    azure_openai_endpoint:
        Azure OpenAI base URL. Falls back to the ``AZURE_OPENAI_ENDPOINT``
        environment variable. Required when any method is ``"vlm"``.
    azure_openai_key:
        Azure OpenAI API key. Falls back to ``AZURE_OPENAI_API_KEY``.
    azure_openai_deployment:
        Model deployment name. Falls back to ``AZURE_OPENAI_DEPLOYMENT``
        (default ``"gpt-4.1"``).
    azure_llm_endpoint:
        Azure OpenAI base URL for the text-only LLM client used by
        ``locator_method="llm_text"``.  Falls back to ``AZURE_LLM_ENDPOINT``.
    azure_llm_key:
        API key for the text LLM client.  Falls back to ``AZURE_LLM_API_KEY``.
    azure_llm_deployment:
        Deployment name for the text LLM client.  Falls back to
        ``AZURE_LLM_DEPLOYMENT`` (default ``"gpt-4.1"``).
    embedding_manager:
        An ``EmbeddingManager`` instance. Required only when
        ``locator_method="heading_similarity"``.
    toc_keywords:
        Custom keyword vocabulary for the lexicon locator and entry extractor.
    lexicon_keyword_only:
        When True and locator_method="lexicon", disable fallback and
        continuation structure rules; only keyword hits are accepted.
    max_toc_search_pages:
        Hard upper limit on how many pages to scan for the ToC.
    document_loader_method:
        Which page loader to use. ``"auto"`` prefers Azure DI for DI-based
        extractor methods when DI credentials are available, otherwise falls
        back to ``"fitz"``.
    """

    def __init__(
        self,
        locator_method: str = "lexicon",
        extractor_method: str = "regex_block",
        hierarchy_method: str = "numeric_prefix",
        azure_openai_endpoint: Optional[str] = None,
        azure_openai_key: Optional[str] = None,
        azure_openai_deployment: Optional[str] = None,
        azure_llm_endpoint: Optional[str] = None,
        azure_llm_key: Optional[str] = None,
        azure_llm_deployment: Optional[str] = None,
        embedding_manager: Optional[Any] = None,
        toc_keywords: Optional[List[str]] = None,
        lexicon_keyword_only: bool = False,
        max_toc_search_pages: int = 20,
        document_loader_method: str = "auto",
    ) -> None:
        if locator_method not in _LOCATOR_METHODS:
            raise ValueError(
                f"locator_method must be one of {_LOCATOR_METHODS}, got {locator_method!r}"
            )
        if extractor_method not in _EXTRACTOR_METHODS:
            raise ValueError(
                f"extractor_method must be one of {_EXTRACTOR_METHODS}, "
                f"got {extractor_method!r}"
            )
        if hierarchy_method not in _HIERARCHY_METHODS:
            raise ValueError(
                f"hierarchy_method must be one of {_HIERARCHY_METHODS}, "
                f"got {hierarchy_method!r}"
            )
        if document_loader_method not in _DOCUMENT_LOADER_METHODS:
            raise ValueError(
                f"document_loader_method must be one of {_DOCUMENT_LOADER_METHODS}, "
                f"got {document_loader_method!r}"
            )

        self.locator_method = locator_method
        self.extractor_method = extractor_method
        self.hierarchy_method = hierarchy_method
        self.max_toc_search_pages = max_toc_search_pages
        self.document_loader_method = document_loader_method
        self._embedding_manager = embedding_manager

        # Build a single shared VLM client (injected into all sub-classes)
        _endpoint = azure_openai_endpoint or os.environ.get("AZURE_OPENAI_ENDPOINT", "")
        _key = azure_openai_key or os.environ.get("AZURE_OPENAI_API_KEY", "")
        _deployment = (
            azure_openai_deployment
            or os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4.1")
        )
        self._vlm_client: Optional[Any] = None
        if _endpoint and _key:
            try:
                from openai import OpenAI
                self._vlm_client = OpenAI(base_url=_endpoint, api_key=_key)
            except ImportError:
                warnings.warn(
                    "openai package not installed; VLM methods will not be available. "
                    "Install with: pip install openai",
                    stacklevel=2,
                )

        # Warn when VLM methods are requested but no client is configured
        _uses_vlm = (
            locator_method == "vlm"
            or extractor_method in {"vlm", "di_image_bbox", "di_text_bbox", "di_text"}
            or hierarchy_method == "vlm"
        )
        if _uses_vlm and self._vlm_client is None:
            warnings.warn(
                "One or more methods are set to 'vlm' but no VLM client could be "
                "configured. Calls to those methods will raise RuntimeError.",
                stacklevel=2,
            )

        # Build a separate text-only LLM client (used by locate_by_llm_text)
        _llm_endpoint = azure_llm_endpoint or os.environ.get("AZURE_LLM_ENDPOINT", "")
        _llm_key = azure_llm_key or os.environ.get("AZURE_LLM_API_KEY", "")
        _llm_deployment = (
            azure_llm_deployment
            or os.environ.get("AZURE_LLM_DEPLOYMENT", "gpt-4.1")
        )
        self._llm_client: Optional[Any] = None
        if _llm_endpoint and _llm_key:
            try:
                from openai import OpenAI
                self._llm_client = OpenAI(base_url=_llm_endpoint, api_key=_llm_key)
            except ImportError:
                pass  # warning already emitted above for the VLM client

        if locator_method == "llm_text" and self._llm_client is None:
            warnings.warn(
                "locator_method='llm_text' but no LLM client could be configured. "
                "Pass azure_llm_endpoint and azure_llm_key, or set AZURE_LLM_ENDPOINT "
                "and AZURE_LLM_API_KEY environment variables.",
                stacklevel=2,
            )

        # Instantiate sub-classes
        self._locator = ToCLocator(
            toc_keywords=toc_keywords,
            vlm_client=self._vlm_client,
            vlm_deployment=_deployment,
            llm_client=self._llm_client,
            llm_deployment=_llm_deployment,
            lexicon_keyword_only=lexicon_keyword_only,
        )
        self._extractor = ToCEntryExtractor(
            toc_keywords=toc_keywords,
            vlm_client=self._vlm_client,
            vlm_deployment=_deployment,
        )
        self._hierarchy_builder = ToCHierarchyBuilder(
            vlm_client=self._vlm_client,
            vlm_deployment=_deployment,
        )
        self._page_resolver = PageResolver()

        # Expose first / last ToC page indices after run() (0-based physical)
        self.last_toc_first_page: Optional[int] = None
        self.last_toc_last_page: Optional[int] = None

    # ------------------------------------------------------------------
    # Primary entry point — returns flat ToCEntry list
    # ------------------------------------------------------------------

    def run(
        self,
        pdf_path: str,
    ) -> List[ToCEntry]:
        """Run the full pipeline and return a flat list of ToCEntry objects.

        This is a convenience wrapper that does not require a DocumentGraph.
        ``pdf_page_start`` / ``pdf_page_end`` are populated directly on each
        ToCEntry using the detected page offset.

        Parameters
        ----------
        pdf_path:
            Path to the PDF file.

        Returns
        -------
        List[ToCEntry]
            One entry per ToC row, with ``pdf_page_start`` / ``pdf_page_end``
            set to 1-based physical page indices.  Empty list when no ToC
            is found.
        """
        all_pages = self._load_pages(pdf_path)
        toc_pages = self._locate(all_pages[: self.max_toc_search_pages], all_pages)
        if not toc_pages:
            self.last_toc_first_page = None
            self.last_toc_last_page = None
            return []

        self.last_toc_first_page = toc_pages[0].page_idx
        self.last_toc_last_page = toc_pages[-1].page_idx
        toc_last = toc_pages[-1].page_idx

        entries = self._extract(toc_pages)
        if not entries:
            return []

        # Detect page offset from the PDF directly (no DocumentGraph needed)
        offset = self._resolve_offset_from_pdf(pdf_path, entries, toc_last)

        max_page = max(len(all_pages) - 1, 0)

        for entry in entries:
            if entry.page_number is not None:
                entry.pdf_page_start = min(
                    max_page, max(0, entry.page_number - 1 + offset)
                )

        for i, entry in enumerate(entries):
            if entry.pdf_page_start is None:
                continue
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

    # ------------------------------------------------------------------
    # Extended entry point — builds StructuralUnit tree in a DocumentGraph
    # ------------------------------------------------------------------

    def run_with_graph(
        self,
        pdf_path: str,
        doc_graph: DocumentGraph,
    ) -> StructuralUnit:
        """Run the full pipeline, populate *doc_graph*, and return the root unit.

        In addition to the flat entry list produced by :meth:`run`, this method:
        1. Builds the StructuralUnit hierarchy and registers it in *doc_graph*.
        2. Resolves physical page indices on every StructuralUnit using
           ``PageResolver`` (prefers the multi-scheme map; falls back to the
           single-offset legacy path).

        Parameters
        ----------
        pdf_path:
            Path to the PDF file.
        doc_graph:
            DocumentGraph to populate. ``structural_units`` will be filled.

        Returns
        -------
        StructuralUnit
            Root of the generated tree (also stored as
            ``doc_graph.structural_root``).
        """
        all_pages = self._load_pages(pdf_path)
        toc_pages = self._locate(all_pages[: self.max_toc_search_pages], all_pages)
        if not toc_pages:
            self.last_toc_first_page = None
            self.last_toc_last_page = None
            root = StructuralUnit(
                title="Document",
                level=0,
                page_start=0,
                page_end=doc_graph.num_pages - 1 if doc_graph.num_pages else 0,
            )
            doc_graph.add_structural_unit(root)
            doc_graph.structural_root = root
            return root

        self.last_toc_first_page = toc_pages[0].page_idx
        self.last_toc_last_page = toc_pages[-1].page_idx
        toc_last = toc_pages[-1].page_idx

        entries = self._extract(toc_pages)

        # Build tree
        root = self._build_hierarchy(entries, toc_pages, doc_graph)

        # Resolve physical pages — try multi-scheme first, fall back to offset
        try:
            phys_to_log = self._page_resolver.build_physical_to_logical_map(
                doc_graph, toc_last
            )
            self._page_resolver.resolve_structural_units(doc_graph, phys_to_log)
        except Exception:
            try:
                self._page_resolver.compute_page_offset(doc_graph, toc_last)
            except Exception as exc:
                warnings.warn(
                    f"ToCPipeline: page resolution failed ({exc}). "
                    "pdf_page_start/end will be None. Set doc_graph.page_offset manually.",
                    stacklevel=2,
                )

        return root

    # ------------------------------------------------------------------
    # Private dispatch helpers
    # ------------------------------------------------------------------

    def _has_azure_di_credentials(self) -> bool:
        return bool(os.environ.get("AZURE_DI_ENDPOINT", "") and os.environ.get("AZURE_DI_KEY", ""))

    def _resolve_document_loader_method(self) -> str:
        if self.document_loader_method != "auto":
            return self.document_loader_method

        if self.extractor_method in {"di_image_bbox", "di_text_bbox", "di_text"}:
            if self._has_azure_di_credentials():
                return "azure_di"
            warnings.warn(
                "DI-based extractor selected but Azure DI credentials are not configured; "
                "falling back to fitz page loading.",
                stacklevel=2,
            )
        return "fitz"

    def _load_pages_from_azure_di(self, pdf_path: str, render_images: bool) -> List[ToCPage]:
        try:
            from azure.ai.documentintelligence import DocumentIntelligenceClient
            from azure.core.credentials import AzureKeyCredential
        except ImportError as exc:
            raise ImportError(
                "azure-ai-documentintelligence is required for document_loader_method='azure_di'."
            ) from exc

        endpoint = os.environ.get("AZURE_DI_ENDPOINT", "")
        api_key = os.environ.get("AZURE_DI_KEY", "")
        model_id = os.environ.get("AZURE_DI_MODEL_ID", "prebuilt-layout")

        if not endpoint or not api_key:
            raise RuntimeError(
                "Azure DI credentials are required for document_loader_method='azure_di'. "
                "Set AZURE_DI_ENDPOINT and AZURE_DI_KEY."
            )

        client = DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
        )

        with open(pdf_path, "rb") as f:
            poller = client.begin_analyze_document(
                model_id=model_id,
                body=f.read(),
                content_type="application/octet-stream",
            )
        result = poller.result()
        if hasattr(result, "as_dict"):
            result_dict = result.as_dict()
        elif hasattr(result, "to_dict"):
            result_dict = result.to_dict()
        else:
            raise RuntimeError("Azure DI result object cannot be converted to a dict.")

        return load_from_azure_di(
            result_dict,
            pdf_path=pdf_path if render_images else None,
            render_images=render_images,
        )

    def _load_pages(self, pdf_path: str) -> List[ToCPage]:
        """Load all pages via document_loader, rendering images when VLM is used."""
        render_images = self.locator_method == "vlm" or self.hierarchy_method == "vlm"
        if self.extractor_method in {"vlm", "di_image_bbox"}:
            render_images = True

        loader_method = self._resolve_document_loader_method()
        if loader_method == "fitz":
            return load_from_fitz(pdf_path, render_images=render_images)
        if loader_method == "azure_di":
            return self._load_pages_from_azure_di(pdf_path, render_images=render_images)
        raise ValueError(f"Unknown document_loader_method: {loader_method!r}")

    def _locate(
        self,
        toc_pages: List[ToCPage],
        all_pages: Optional[List[ToCPage]] = None,
    ) -> List[ToCPage]:
        """Dispatch to the configured ToCLocator method."""
        if self.locator_method == "lexicon":
            return self._locator.locate_by_lexicon(toc_pages)
        elif self.locator_method == "geometry":
            return self._locator.locate_by_geometry(toc_pages)
        elif self.locator_method == "heading_similarity":
            return self._locator.locate_by_heading_similarity(
                toc_pages, all_pages=all_pages
            )
        elif self.locator_method == "vlm":
            return self._locator.locate_by_vlm(toc_pages)
        elif self.locator_method == "llm_text":
            return self._locator.locate_by_llm_text(toc_pages)
        elif self.locator_method == "page_number_density":
            return self._locator.locate_by_page_number_density(toc_pages)
        elif self.locator_method == "cross_reference_validity":
            total_pages = len(all_pages) if all_pages else len(toc_pages)
            return self._locator.locate_by_cross_reference_validity(
                toc_pages, total_pages=total_pages
            )
        raise ValueError(f"Unknown locator_method: {self.locator_method!r}")

    def _extract(self, toc_pages: List[ToCPage]) -> List[ToCEntry]:
        """Dispatch to the configured ToCEntryExtractor method."""
        extract_fn_map = {
            "regex_block": self._extractor.extract_by_regex_block,
            "regex_merge_bbox": self._extractor.extract_by_regex_merge_bbox,
            "regex_concat": self._extractor.extract_by_regex_concat,
            "vlm": self._extractor.extract_by_vlm,
            "di_image_bbox": self._extractor.extract_by_di_image_bbox,
            "di_text_bbox": self._extractor.extract_by_di_text_bbox,
            "di_text": self._extractor.extract_by_di_text,
        }
        extract_fn = extract_fn_map.get(self.extractor_method)
        if extract_fn is None:
            raise ValueError(f"Unknown extractor_method: {self.extractor_method!r}")

        entries: List[ToCEntry] = []
        for toc_page in toc_pages:
            entries.extend(extract_fn(toc_page))
        return entries

    def _build_hierarchy(
        self,
        entries: List[ToCEntry],
        toc_pages: List[ToCPage],
        doc_graph: Optional[DocumentGraph],
    ) -> StructuralUnit:
        """Dispatch to the configured ToCHierarchyBuilder method."""
        if self.hierarchy_method == "numeric_prefix":
            return self._hierarchy_builder.build_by_numeric_prefix(entries, doc_graph)
        elif self.hierarchy_method == "indentation":
            return self._hierarchy_builder.build_by_indentation(
                entries, toc_pages, doc_graph
            )
        elif self.hierarchy_method == "vlm":
            return self._hierarchy_builder.build_by_vlm(entries, toc_pages, doc_graph)
        raise ValueError(f"Unknown hierarchy_method: {self.hierarchy_method!r}")

    def _resolve_offset_from_pdf(
        self,
        pdf_path: str,
        entries: List[ToCEntry],
        toc_last_physical_page: int,
    ) -> int:
        """Open the PDF briefly to run detect_page_offset_from_pdf."""
        try:
            import fitz  # type: ignore
        except ImportError:
            return 0
        doc = fitz.open(pdf_path)
        try:
            return self._page_resolver.detect_page_offset_from_pdf(
                doc, entries, toc_last_physical_page
            )
        finally:
            doc.close()
