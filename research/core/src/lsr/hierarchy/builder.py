"""Hierarchy builder for intra-page document structure.

This module implements algorithms to transform flat lists of bounding boxes
into hierarchical tree structures based on spatial relationships and styling.
"""

from typing import List, Optional
from lsr.models import DocumentNode, NodeType, BoundingBox


class HierarchyBuilder:
    """Build hierarchical document structure from flat elements.
    
    This class implements spatial clustering and tree construction algorithms
    to organize flat lists of text boxes into meaningful hierarchical structures.
    """

    def __init__(
        self,
        column_threshold: float = 0.05,
        line_spacing_threshold: float = 2.0,
    ):
        """Initialize the hierarchy builder.
        
        Args:
            column_threshold: Threshold for detecting columns (normalized)
            line_spacing_threshold: Multiplier for line height to group into paragraphs
        """
        self.column_threshold = column_threshold
        self.line_spacing_threshold = line_spacing_threshold

    def build(self, page_node: DocumentNode) -> DocumentNode:
        """Build hierarchical structure for a page.
        
        Args:
            page_node: Page node with flat list of text children
            
        Returns:
            Page node with hierarchical structure
        """
        if not page_node.children:
            return page_node

        # Sort children by reading order (top-to-bottom, left-to-right)
        sorted_children = self._sort_by_reading_order(page_node.children)

        # Group into paragraphs based on spatial proximity
        paragraphs = self._group_into_paragraphs(sorted_children)

        # Replace flat children with hierarchical structure
        page_node.children = []
        for para_lines in paragraphs:
            para_node = self._create_paragraph_node(para_lines)
            page_node.add_child(para_node)

        return page_node

    def _sort_by_reading_order(
        self, nodes: List[DocumentNode]
    ) -> List[DocumentNode]:
        """Sort nodes in reading order (top-to-bottom, left-to-right).
        
        Args:
            nodes: List of document nodes
            
        Returns:
            Sorted list of nodes
        """
        def sort_key(node: DocumentNode):
            if node.bbox:
                return (node.bbox.y, node.bbox.x)
            return (0, 0)

        return sorted(nodes, key=sort_key)

    def _group_into_paragraphs(
        self, nodes: List[DocumentNode]
    ) -> List[List[DocumentNode]]:
        """Group text nodes into paragraphs based on spatial proximity.
        
        Args:
            nodes: Sorted list of text nodes
            
        Returns:
            List of paragraph groups (each is a list of nodes)
        """
        if not nodes:
            return []

        paragraphs = []
        current_paragraph = [nodes[0]]

        for i in range(1, len(nodes)):
            prev_node = nodes[i - 1]
            curr_node = nodes[i]

            if self._should_merge_to_paragraph(prev_node, curr_node):
                current_paragraph.append(curr_node)
            else:
                paragraphs.append(current_paragraph)
                current_paragraph = [curr_node]

        # Add last paragraph
        if current_paragraph:
            paragraphs.append(current_paragraph)

        return paragraphs

    def _should_merge_to_paragraph(
        self, prev_node: DocumentNode, curr_node: DocumentNode
    ) -> bool:
        """Determine if current node should be merged with previous paragraph.
        
        Args:
            prev_node: Previous node
            curr_node: Current node
            
        Returns:
            True if nodes should be in same paragraph
        """
        if not prev_node.bbox or not curr_node.bbox:
            return False

        # Check vertical spacing
        vertical_gap = curr_node.bbox.y - prev_node.bbox.y2
        avg_height = (prev_node.bbox.height + curr_node.bbox.height) / 2

        # If gap is small relative to line height, same paragraph
        if vertical_gap <= avg_height * self.line_spacing_threshold:
            # Also check horizontal alignment (same column)
            x_overlap = min(
                abs(prev_node.bbox.x - curr_node.bbox.x),
                abs(prev_node.bbox.x2 - curr_node.bbox.x2),
            )

            if x_overlap <= self.column_threshold:
                return True

        return False

    def _create_paragraph_node(
        self, lines: List[DocumentNode]
    ) -> DocumentNode:
        """Create a paragraph node from a group of line nodes.
        
        Args:
            lines: List of line nodes
            
        Returns:
            Paragraph node containing the lines
        """
        if not lines:
            return DocumentNode(node_type=NodeType.PARAGRAPH)

        # Calculate bounding box for entire paragraph
        bboxes = [line.bbox for line in lines if line.bbox]
        if bboxes:
            x_min = min(bb.x for bb in bboxes)
            y_min = min(bb.y for bb in bboxes)
            x_max = max(bb.x2 for bb in bboxes)
            y_max = max(bb.y2 for bb in bboxes)
            page = bboxes[0].page

            para_bbox = BoundingBox(
                x=x_min,
                y=y_min,
                width=x_max - x_min,
                height=y_max - y_min,
                page=page,
            )
        else:
            para_bbox = None

        # Combine text
        text = " ".join(line.text for line in lines if line.text)

        para_node = DocumentNode(
            node_type=NodeType.PARAGRAPH,
            text=text,
            bbox=para_bbox,
            confidence=min(line.confidence for line in lines),
        )

        # Add lines as children
        for line in lines:
            para_node.add_child(line)

        return para_node
