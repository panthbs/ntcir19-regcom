"""Hierarchy construction for intra-page document structure."""

from lsr.hierarchy.builder import HierarchyBuilder
from lsr.hierarchy.toc_document_extractor import ToCExtractor
from lsr.hierarchy.toc_models import ToCEntry, ToCPage
from lsr.hierarchy.toc_locator import ToCLocator
from lsr.hierarchy.toc_entry_extractor import ToCEntryExtractor
from lsr.hierarchy.toc_hierarchy_builder import ToCHierarchyBuilder
from lsr.hierarchy.toc_page_resolver import PageResolver
from lsr.hierarchy.toc_pipeline import ToCPipeline

ToCDocumentExtractor = ToCExtractor

__all__ = [
    "HierarchyBuilder",
    "ToCLocator",
    "ToCEntryExtractor",
    "ToCHierarchyBuilder",
    "PageResolver",
    "ToCPipeline",
    "ToCDocumentExtractor",
    "ToCEntry",
    "ToCPage",
    "ToCExtractor",
]
