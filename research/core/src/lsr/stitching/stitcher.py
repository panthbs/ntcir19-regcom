"""Cross-page stitching engine for merging discontinuous entities.

This module implements rule-based stateful parsing to detect and merge
entities that span across page boundaries (tables, paragraphs).
"""

from typing import List, Optional, Tuple
from enum import Enum
from lsr.models import DocumentNode, NodeType, BoundingBox


class ContinuationState(Enum):
    """States for detecting cross-page continuations."""
    CLOSED = "closed"  # Entity is complete
    OPEN_SENTENCE = "open_sentence"  # Sentence doesn't end with punctuation
    OPEN_TABLE = "open_table"  # Table continues to next page
    OPEN_LIST = "open_list"  # List continues to next page


class CrossPageStitcher:
    """Stitch discontinuous entities across page boundaries.
    
    This class implements rule-based algorithms to detect "open states"
    at page ends and merge them with corresponding entities on the next page.
    """

    def __init__(
        self,
        enable_sentence_stitching: bool = True,
        enable_table_stitching: bool = True,
    ):
        """Initialize the cross-page stitcher.
        
        Args:
            enable_sentence_stitching: Enable paragraph/sentence stitching
            enable_table_stitching: Enable table stitching
        """
        self.enable_sentence_stitching = enable_sentence_stitching
        self.enable_table_stitching = enable_table_stitching

    def stitch(self, page_nodes: List[DocumentNode]) -> DocumentNode:
        """Stitch multiple page trees into a unified document tree.
        
        Args:
            page_nodes: List of page nodes with hierarchical structure
            
        Returns:
            Unified document node with cross-page entities merged
        """
        if not page_nodes:
            return DocumentNode(node_type=NodeType.DOCUMENT)

        # Create document root
        doc_root = DocumentNode(node_type=NodeType.DOCUMENT)

        # Process pages sequentially
        prev_page = None
        for page_node in page_nodes:
            if prev_page is not None:
                # Check for continuations from previous page
                self._stitch_pages(prev_page, page_node)

            doc_root.add_child(page_node)
            prev_page = page_node

        return doc_root

    def _stitch_pages(
        self, prev_page: DocumentNode, curr_page: DocumentNode
    ) -> None:
        """Stitch two consecutive pages.
        
        This modifies both pages in-place by merging cross-page entities.
        
        Args:
            prev_page: Previous page node
            curr_page: Current page node
        """
        # Get last element of previous page
        if not prev_page.children:
            return

        last_elem = prev_page.children[-1]
        state = self._detect_continuation_state(last_elem)

        if state == ContinuationState.CLOSED:
            return  # Nothing to stitch

        # Find matching element on current page
        if state == ContinuationState.OPEN_SENTENCE:
            self._stitch_paragraphs(prev_page, curr_page, last_elem)
        elif state == ContinuationState.OPEN_TABLE:
            self._stitch_tables(prev_page, curr_page, last_elem)

    def _detect_continuation_state(
        self, node: DocumentNode
    ) -> ContinuationState:
        """Detect if a node has an open continuation state.
        
        Args:
            node: Node to check (typically last node on page)
            
        Returns:
            ContinuationState indicating if/how node continues
        """
        if node.node_type == NodeType.TABLE:
            # Table stitching logic (simplified)
            return ContinuationState.OPEN_TABLE

        if node.node_type == NodeType.PARAGRAPH:
            # Check if paragraph ends with sentence-ending punctuation
            text = node.get_all_text().strip()
            if text and not self._ends_with_sentence_terminator(text):
                return ContinuationState.OPEN_SENTENCE

        return ContinuationState.CLOSED

    def _ends_with_sentence_terminator(self, text: str) -> bool:
        """Check if text ends with sentence-ending punctuation.
        
        Args:
            text: Text to check
            
        Returns:
            True if text ends with '.', '!', '?', or ':'
        """
        sentence_terminators = ('.', '!', '?', ':', '。', '!', '?')
        return text.rstrip().endswith(sentence_terminators)

    def _stitch_paragraphs(
        self,
        prev_page: DocumentNode,
        curr_page: DocumentNode,
        last_para: DocumentNode,
    ) -> None:
        """Stitch paragraphs across page boundary.
        
        Args:
            prev_page: Previous page node
            curr_page: Current page node
            last_para: Last paragraph from previous page
        """
        if not self.enable_sentence_stitching:
            return

        if not curr_page.children:
            return

        # Get first paragraph of current page
        first_elem = curr_page.children[0]
        if first_elem.node_type != NodeType.PARAGRAPH:
            return

        # Check spatial alignment (should be in same column)
        if not self._are_spatially_aligned(last_para, first_elem):
            return

        # Merge paragraphs
        merged_text = last_para.text + " " + first_elem.text
        last_para.text = merged_text

        # Merge children (line nodes)
        for child in first_elem.children:
            last_para.add_child(child)

        # Update bounding box to span both paragraphs
        if last_para.bbox and first_elem.bbox:
            last_para.bbox = BoundingBox(
                x=min(last_para.bbox.x, first_elem.bbox.x),
                y=last_para.bbox.y,
                width=max(last_para.bbox.x2, first_elem.bbox.x2)
                - min(last_para.bbox.x, first_elem.bbox.x),
                height=(first_elem.bbox.y2 - last_para.bbox.y),
                page=last_para.bbox.page,  # Keep original page reference
            )

        # Mark as cross-page entity
        last_para.metadata["cross_page"] = True
        last_para.metadata["end_page"] = first_elem.bbox.page if first_elem.bbox else None

        # Remove first paragraph from current page (it's now merged)
        curr_page.remove_child(first_elem)

    def _stitch_tables(
        self,
        prev_page: DocumentNode,
        curr_page: DocumentNode,
        last_table: DocumentNode,
    ) -> None:
        """Stitch tables across page boundary.
        
        Args:
            prev_page: Previous page node
            curr_page: Current page node
            last_table: Last table from previous page
        """
        if not self.enable_table_stitching:
            return

        if not curr_page.children:
            return

        # Get first element of current page
        first_elem = curr_page.children[0]
        if first_elem.node_type != NodeType.TABLE:
            return

        # Check if tables are continuation (similar structure/alignment)
        if not self._are_tables_continuation(last_table, first_elem):
            return

        # Merge table rows
        for row in first_elem.children:
            last_table.add_child(row)

        # Update metadata
        last_table.metadata["cross_page"] = True
        last_table.metadata["end_page"] = first_elem.bbox.page if first_elem.bbox else None

        # Remove first table from current page
        curr_page.remove_child(first_elem)

    def _are_spatially_aligned(
        self, node1: DocumentNode, node2: DocumentNode, threshold: float = 0.1
    ) -> bool:
        """Check if two nodes are spatially aligned (same column).
        
        Args:
            node1: First node
            node2: Second node
            threshold: Alignment threshold (normalized)
            
        Returns:
            True if nodes are aligned horizontally
        """
        if not node1.bbox or not node2.bbox:
            return False

        # Check left edge alignment
        x_diff = abs(node1.bbox.x - node2.bbox.x)
        return x_diff <= threshold

    def _are_tables_continuation(
        self, table1: DocumentNode, table2: DocumentNode
    ) -> bool:
        """Check if two tables are likely continuations of each other.
        
        This is a simplified heuristic. A more robust version would check:
        - Number of columns
        - Column widths
        - Styling consistency
        
        Args:
            table1: First table
            table2: Second table
            
        Returns:
            True if tables are likely continuations
        """
        # Simplified: check if spatially aligned
        return self._are_spatially_aligned(table1, table2)
