"""Azure Document Intelligence adapter.

This module provides an adapter for Azure Document Intelligence (formerly Form Recognizer)
to normalize its output into the LSR DocumentStructure format.
"""

from typing import Optional, Dict, Any, List
import os
from dataclasses import dataclass

from lsr.models import (
    DocumentStructure,
    DocumentNode,
    NodeType,
    BoundingBox,
    TextStyle,
)


@dataclass
class AzureConfig:
    """Configuration for Azure Document Intelligence."""
    endpoint: str
    api_key: str
    api_version: str = "2024-11-30"
    model_id: str = "prebuilt-layout"


class AzureDocumentIntelligenceAdapter:
    """Adapter for Azure Document Intelligence API.
    
    This adapter consumes the JSON output from Azure DI and transforms it
    into normalized LSR DocumentStructure objects.
    
    Attributes:
        config: Azure DI configuration including endpoint and credentials
        client: Azure DocumentAnalysisClient (lazy-loaded)
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        api_key: Optional[str] = None,
        api_version: str = "2024-11-30",
        model_id: str = "prebuilt-layout",
    ):
        """Initialize the Azure DI adapter.
        
        Args:
            endpoint: Azure DI endpoint URL (or use AZURE_DI_ENDPOINT env var)
            api_key: Azure DI API key (or use AZURE_DI_KEY env var)
            api_version: API version to use
            model_id: Model ID for document analysis
        """
        self.config = AzureConfig(
            endpoint=endpoint or os.getenv("AZURE_DI_ENDPOINT", ""),
            api_key=api_key or os.getenv("AZURE_DI_KEY", ""),
            api_version=api_version,
            model_id=model_id,
        )
        self._client = None

    @property
    def client(self):
        """Lazy-load Azure Document Analysis client."""
        if self._client is None:
            try:
                from azure.ai.documentintelligence import DocumentIntelligenceClient
                from azure.core.credentials import AzureKeyCredential

                self._client = DocumentIntelligenceClient(
                    endpoint=self.config.endpoint,
                    credential=AzureKeyCredential(self.config.api_key),
                )
            except ImportError:
                raise ImportError(
                    "Azure Document Intelligence SDK not installed. "
                    "Install with: poetry add azure-ai-documentintelligence"
                )
        return self._client

    def analyze_document(
        self,
        document_path: str,
        **kwargs,
    ) -> DocumentStructure:
        """Analyze a document and return normalized structure.
        
        Args:
            document_path: Path to the document file
            **kwargs: Additional parameters for Azure DI API
            
        Returns:
            DocumentStructure with normalized hierarchy
        """
        # Read document
        with open(document_path, "rb") as f:
            document_bytes = f.read()

        # Call Azure DI API (SDK v1.0.2+)
        poller = self.client.begin_analyze_document(
            model_id=self.config.model_id,
            body=document_bytes,
            content_type="application/octet-stream",
            **kwargs,
        )
        result = poller.result()

        # Convert to LSR format
        return self._convert_to_lsr_format(result)

    def analyze_document_from_url(
        self,
        document_url: str,
        **kwargs,
    ) -> DocumentStructure:
        """Analyze a document from URL and return normalized structure.
        
        Args:
            document_url: URL to the document
            **kwargs: Additional parameters for Azure DI API
            
        Returns:
            DocumentStructure with normalized hierarchy
        """
        # For URL sources in SDK v1.0.2, use a dict with 'url_source' key
        from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
        
        poller = self.client.begin_analyze_document(
            model_id=self.config.model_id,
            body=AnalyzeDocumentRequest(url_source=document_url),
            **kwargs,
        )
        result = poller.result()

        return self._convert_to_lsr_format(result)

    def _convert_to_lsr_format(self, azure_result: Any) -> DocumentStructure:
        """Convert Azure DI result to LSR DocumentStructure.
        
        Args:
            azure_result: Raw result from Azure DI API
            
        Returns:
            Normalized DocumentStructure
        """
        # Create root document node
        root = DocumentNode(
            node_type=NodeType.DOCUMENT,
            text="",
            metadata={"model_id": self.config.model_id},
        )

        # Process pages
        num_pages = len(azure_result.pages) if azure_result.pages else 0
        
        for page_idx, page in enumerate(azure_result.pages or []):
            page_node = self._convert_page(page, page_idx)
            root.add_child(page_node)

        # Create document structure
        structure = DocumentStructure(
            root=root,
            num_pages=num_pages,
            source="azure_di",
            metadata={
                "api_version": self.config.api_version,
                "content": azure_result.content if hasattr(azure_result, "content") else "",
            },
        )

        return structure

    def _convert_page(self, page: Any, page_idx: int) -> DocumentNode:
        """Convert an Azure DI page to DocumentNode.
        
        Args:
            page: Azure DI page object
            page_idx: Zero-indexed page number
            
        Returns:
            DocumentNode representing the page
        """
        # Get page dimensions
        width = page.width if hasattr(page, "width") else 1.0
        height = page.height if hasattr(page, "height") else 1.0

        page_node = DocumentNode(
            node_type=NodeType.PAGE,
            text="",
            bbox=BoundingBox(x=0, y=0, width=1.0, height=1.0, page=page_idx),
            metadata={
                "page_number": page_idx + 1,
                "unit": page.unit if hasattr(page, "unit") else "pixel",
                "width": width,
                "height": height,
                "angle": page.angle if hasattr(page, "angle") else 0,
            },
        )

        # Process lines (will be organized into hierarchy later)
        if hasattr(page, "lines"):
            for line in page.lines:
                line_node = self._convert_line(line, page_idx, width, height)
                page_node.add_child(line_node)

        # Process words as fallback if no lines
        elif hasattr(page, "words"):
            for word in page.words:
                word_node = self._convert_word(word, page_idx, width, height)
                page_node.add_child(word_node)

        return page_node

    def _convert_line(
        self, line: Any, page_idx: int, page_width: float, page_height: float
    ) -> DocumentNode:
        """Convert an Azure DI line to DocumentNode.
        
        Args:
            line: Azure DI line object
            page_idx: Zero-indexed page number
            page_width: Page width for normalization
            page_height: Page height for normalization
            
        Returns:
            DocumentNode representing the line
        """
        # Extract bounding box (Azure uses polygon, we convert to bbox)
        bbox = self._polygon_to_bbox(
            line.polygon, page_idx, page_width, page_height
        )

        # Create line node
        line_node = DocumentNode(
            node_type=NodeType.TEXT,
            text=line.content,
            bbox=bbox,
            confidence=getattr(line, "confidence", 1.0),
            metadata={
                "spans": [
                    {"offset": span.offset, "length": span.length}
                    for span in (line.spans or [])
                ],
            },
        )

        return line_node

    def _convert_word(
        self, word: Any, page_idx: int, page_width: float, page_height: float
    ) -> DocumentNode:
        """Convert an Azure DI word to DocumentNode.
        
        Args:
            word: Azure DI word object
            page_idx: Zero-indexed page number
            page_width: Page width for normalization
            page_height: Page height for normalization
            
        Returns:
            DocumentNode representing the word
        """
        bbox = self._polygon_to_bbox(
            word.polygon, page_idx, page_width, page_height
        )

        word_node = DocumentNode(
            node_type=NodeType.TEXT,
            text=word.content,
            bbox=bbox,
            confidence=getattr(word, "confidence", 1.0),
        )

        return word_node

    def _polygon_to_bbox(
        self,
        polygon: List[float],
        page_idx: int,
        page_width: float,
        page_height: float,
    ) -> BoundingBox:
        """Convert Azure DI polygon to normalized BoundingBox.
        
        Azure DI returns polygons as [x1, y1, x2, y2, x3, y3, x4, y4].
        We convert to normalized bbox (0-1 range).
        
        Args:
            polygon: List of polygon coordinates
            page_idx: Zero-indexed page number
            page_width: Page width for normalization
            page_height: Page height for normalization
            
        Returns:
            Normalized BoundingBox
        """
        if not polygon or len(polygon) < 8:
            return BoundingBox(x=0, y=0, width=0, height=0, page=page_idx)

        # Extract x and y coordinates
        xs = [polygon[i] for i in range(0, len(polygon), 2)]
        ys = [polygon[i] for i in range(1, len(polygon), 2)]

        # Calculate bounding box
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)

        # Normalize to 0-1 range
        return BoundingBox(
            x=x_min / page_width if page_width > 0 else 0,
            y=y_min / page_height if page_height > 0 else 0,
            width=(x_max - x_min) / page_width if page_width > 0 else 0,
            height=(y_max - y_min) / page_height if page_height > 0 else 0,
            page=page_idx,
        )
