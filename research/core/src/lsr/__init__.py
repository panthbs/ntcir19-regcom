"""Logical Structure Reconstruction (LSR) Package.

A semantic stitching layer for reconstructing unified document structures
from page-wise commercial OCR outputs to enhance RAG performance.
"""

__version__ = "0.1.0"
__author__ = "panthbs"

from lsr.adapters import AzureDocumentIntelligenceAdapter
from lsr.hierarchy import HierarchyBuilder
from lsr.stitching import CrossPageStitcher

__all__ = [
    "AzureDocumentIntelligenceAdapter",
    "HierarchyBuilder",
    "CrossPageStitcher",
]
