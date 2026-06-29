"""Core data models for document structure representation.

This module implements the graph-based representation described in the research methodology,
including typed edges for semantic relationships and structural units from ToC.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional, Dict, Any, Tuple, Union, TYPE_CHECKING
from uuid import uuid4


class NodeType(Enum):
    """Types of nodes in the document hierarchy."""
    # Document structure
    DOCUMENT = "document"
    PAGE = "page"
    
    # Structural nodes (from ToC)
    SECTION = "section"
    SECTION_HEADER = "section_header"
    
    # Content blocks
    PARAGRAPH = "paragraph"
    TEXT_BLOCK = "text_block"
    TABLE = "table"
    TABLE_ROW = "table_row"
    TABLE_CELL = "table_cell"
    LIST = "list"
    LIST_ITEM = "list_item"
    IMAGE = "image"
    FIGURE = "figure"
    CAPTION = "caption"
    FORM_FIELD = "form_field"
    
    # Artifacts (to be filtered during stitching)
    PAGE_HEADER = "page_header"
    PAGE_FOOTER = "page_footer"
    PAGE_NUMBER = "page_number"
    FOOTNOTE = "footnote"
    
    # Legacy
    TITLE = "title"
    HEADING = "heading"
    FOOTER = "footer"
    HEADER = "header"
    TEXT = "text"


class EdgeType(Enum):
    """Types of edges in the document graph.
    
    Based on the research methodology's edge taxonomy.
    """
    # Flow edges
    CONTINUES_TO = "continues_to"  # Sequential flow (within/cross-page)
    PRECEDES = "precedes"  # Temporal ordering
    
    # Hierarchy edges
    BELONGS_TO = "belongs_to"  # Content belongs to section
    CONTAINS = "contains"  # Parent contains child
    
    # Reference edges
    REFERS_TO = "refers_to"  # Text references table/figure
    CITED_BY = "cited_by"  # Reverse reference
    
    # Merge edges
    SAME_AS = "same_as"  # Entity merge (split tables/paragraphs)


@dataclass
class BoundingBox:
    """Bounding box coordinates (normalized 0-1)."""
    x: float  # Left
    y: float  # Top
    width: float
    height: float
    page: int = 0  # Page number (0-indexed)

    @property
    def x2(self) -> float:
        """Right edge."""
        return self.x + self.width

    @property
    def y2(self) -> float:
        """Bottom edge."""
        return self.y + self.height

    @property
    def center_x(self) -> float:
        """Horizontal center."""
        return self.x + self.width / 2

    @property
    def center_y(self) -> float:
        """Vertical center."""
        return self.y + self.height / 2

    def overlaps(self, other: "BoundingBox") -> bool:
        """Check if this box overlaps with another."""
        return not (
            self.x2 < other.x or
            self.x > other.x2 or
            self.y2 < other.y or
            self.y > other.y2
        )

    def area(self) -> float:
        """Calculate area of bounding box."""
        return self.width * self.height

    def intersection_area(self, other: "BoundingBox") -> float:
        """Return the area of the intersection rectangle with *other*.

        Returns 0.0 when the two boxes do not overlap, or when they are on
        different pages (containment across pages is physically impossible).
        """
        if self.page != other.page:
            return 0.0
        ix1 = max(self.x, other.x)
        iy1 = max(self.y, other.y)
        ix2 = min(self.x2, other.x2)
        iy2 = min(self.y2, other.y2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        return (ix2 - ix1) * (iy2 - iy1)

    def containment_ratio(self, outer: "BoundingBox") -> float:
        """Fraction of *self* that lies inside *outer*.

        Returns a value in [0, 1].  A value above the chosen threshold
        (typically 0.85) means *self* should be treated as a child of *outer*.
        """
        if self.area() == 0.0:
            return 0.0
        return self.intersection_area(outer) / self.area()


@dataclass
class TextStyle:
    """Text styling information."""
    font_family: Optional[str] = None
    font_size: Optional[float] = None
    is_bold: bool = False
    is_italic: bool = False
    is_underline: bool = False
    color: Optional[str] = None
    
    def to_vector(self) -> List[float]:
        """Convert style to feature vector for similarity computation."""
        return [
            float(self.font_size or 12.0),
            float(self.is_bold),
            float(self.is_italic),
            float(self.is_underline),
        ]


@dataclass
class DocumentNode:
    """A node in the document graph.
    
    Represents content blocks (paragraphs, tables) or structural units (sections).
    Supports both tree-based (via children) and graph-based (via edges in DocumentGraph) traversal.
    """
    node_id: str = field(default_factory=lambda: str(uuid4()))
    node_type: NodeType = NodeType.TEXT
    text: str = ""
    bbox: Optional[BoundingBox] = None
    style: Optional[TextStyle] = None
    confidence: float = 1.0
    
    # Tree structure (legacy, for backward compatibility)
    children: List["DocumentNode"] = field(default_factory=list)
    parent: Optional["DocumentNode"] = None
    
    # Graph attributes
    embedding: Optional[List[float]] = None  # Vector embedding for semantic similarity
    parent_section_id: Optional[str] = None  # Quick reference to containing section
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_child(self, child: "DocumentNode") -> None:
        """Add a child node."""
        child.parent = self
        self.children.append(child)

    def remove_child(self, child: "DocumentNode") -> None:
        """Remove a child node."""
        if child in self.children:
            child.parent = None
            self.children.remove(child)

    def get_all_text(self) -> str:
        """Recursively get all text from this node and descendants."""
        texts = [self.text] if self.text else []
        for child in self.children:
            texts.append(child.get_all_text())
        return " ".join(filter(None, texts))

    def get_descendants(self) -> List["DocumentNode"]:
        """Get all descendant nodes."""
        descendants = []
        for child in self.children:
            descendants.append(child)
            descendants.extend(child.get_descendants())
        return descendants

    def is_leaf(self) -> bool:
        """Check if this is a leaf node."""
        return len(self.children) == 0

    def depth(self) -> int:
        """Calculate depth of this node in the tree."""
        if not self.children:
            return 1
        return 1 + max(child.depth() for child in self.children)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "node_id": self.node_id,
            "node_type": self.node_type.value,
            "text": self.text,
            "bbox": {
                "x": self.bbox.x,
                "y": self.bbox.y,
                "width": self.bbox.width,
                "height": self.bbox.height,
                "page": self.bbox.page,
            } if self.bbox else None,
            "style": {
                "font_family": self.style.font_family,
                "font_size": self.style.font_size,
                "is_bold": self.style.is_bold,
                "is_italic": self.style.is_italic,
                "is_underline": self.style.is_underline,
                "color": self.style.color,
            } if self.style else None,
            "confidence": self.confidence,
            "metadata": self.metadata,
            "children": [child.to_dict() for child in self.children],
        }


@dataclass
class StructuralUnit:
    """Represents a structural unit from Table of Contents.
    
    These are "super nodes" that form the skeleton of the document,
    derived from ToC entries. Used for top-down guidance in stitching.

    Page number fields:
        page_start / page_end       : Logical ordinal within the numbering scheme
                                      (e.g. "Chapter 1 ... 5" → page_start=5).
        page_start_label / page_end_label : Raw label from TOC (e.g. "iv", "A-3").
                                      Display-only; do not use in arithmetic.
        page_scheme                 : Numbering scheme ("arabic", "roman",
                                      "alpha-A", "alpha-B", …).
        pdf_page_start / pdf_page_end : Physical 0-based PDF page indices after
                                      the page map is resolved.  Use these for
                                      matching against node.bbox.page.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    title: str = ""
    level: int = 1  # 1=Chapter, 2=Section, 3=Subsection, etc.
    # Logical page numbers from TOC text (ordinal within their scheme)
    page_start: int = 0
    page_end: Optional[int] = None
    # Raw label strings as they appear in the TOC (display-only, no arithmetic)
    page_start_label: str = ""          # e.g. "iv", "A-3", "21"
    page_end_label: Optional[str] = None
    # Page-numbering scheme: "arabic" | "roman" | "alpha-A" | "alpha-B" | …
    page_scheme: str = "arabic"
    # Physical 0-based PDF page indices (set after map is resolved)
    pdf_page_start: Optional[int] = None
    pdf_page_end: Optional[int] = None

    # Tree structure
    parent_id: Optional[str] = None
    # child_ids stores either str UUIDs (correct, via build_structural_skeleton)
    # or StructuralUnit objects (legacy notebook pattern). Use get_children() for
    # safe access regardless of which form is stored.
    child_ids: List[Any] = field(default_factory=list)
    
    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_children(
        self,
        doc_graph: Optional["DocumentGraph"] = None,
    ) -> 'List[StructuralUnit]':
        """Return children as StructuralUnit objects.

        Handles both storage forms:
        - child_ids contains str  → look up in doc_graph.structural_units
        - child_ids contains StructuralUnit objects → return directly
        """
        children = []
        for item in self.child_ids:
            if isinstance(item, str):
                if doc_graph is not None:
                    unit = doc_graph.structural_units.get(item)
                    if unit:
                        children.append(unit)
            elif isinstance(item, StructuralUnit):
                children.append(item)
        return children
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "id": self.id,
            "title": self.title,
            "level": self.level,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "page_start_label": self.page_start_label,
            "page_end_label": self.page_end_label,
            "page_scheme": self.page_scheme,
            "pdf_page_start": self.pdf_page_start,
            "pdf_page_end": self.pdf_page_end,
            "parent_id": self.parent_id,
            # Serialise child_ids as strings regardless of storage form
            "child_ids": [
                item if isinstance(item, str) else item.id
                for item in self.child_ids
            ],
            "metadata": self.metadata,
        }


@dataclass
class Edge:
    """Represents a typed edge in the document graph.
    
    Edges encode semantic relationships between nodes beyond parent-child hierarchy.
    """
    edge_id: str = field(default_factory=lambda: str(uuid4()))
    source_id: str = ""  # Source node ID
    target_id: str = ""  # Target node ID
    edge_type: EdgeType = EdgeType.CONTAINS
    confidence: float = 1.0
    
    # Metadata (e.g., scoring components, reasoning)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "edge_id": self.edge_id,
            "source_id": self.source_id,
            "target_id": self.target_id,
            "edge_type": self.edge_type.value,
            "confidence": self.confidence,
            "metadata": self.metadata,
        }


@dataclass
class DocumentGraph:
    """Graph-based representation of document structure.
    
    Implements the proposed architecture from research methodology:
    - Nodes: Content blocks + Structural units
    - Edges: Typed relationships (CONTINUES_TO, BELONGS_TO, REFERS_TO, SAME_AS)
    """
    doc_id: str = field(default_factory=lambda: str(uuid4()))
    
    # Nodes stored as dictionary for O(1) lookup
    nodes: Dict[str, DocumentNode] = field(default_factory=dict)
    
    # Structural skeleton (from ToC)
    structural_units: Dict[str, StructuralUnit] = field(default_factory=dict)
    structural_root: Optional[StructuralUnit] = None
    
    # Edges
    edges: List[Edge] = field(default_factory=list)
    
    # Metadata
    num_pages: int = 0
    source: str = ""
    # Offset mapping logical TOC page numbers to physical 0-based PDF page indices.
    # pdf_page_index = toc_page_number - 1 + page_offset
    # Populated automatically by ToCExtractor.compute_page_offset(); can be
    # set manually before calling that method to skip auto-detection.
    page_offset: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def add_node(self, node: DocumentNode) -> None:
        """Add a node to the graph."""
        self.nodes[node.node_id] = node
    
    def get_node(self, node_id: str) -> Optional[DocumentNode]:
        """Get a node by ID."""
        return self.nodes.get(node_id)
    
    def add_edge(self, edge: Edge) -> None:
        """Add an edge to the graph."""
        self.edges.append(edge)
    
    def add_structural_unit(self, unit: StructuralUnit) -> None:
        """Add a structural unit (section) to the graph."""
        self.structural_units[unit.id] = unit
    
    def get_edges_by_type(self, edge_type: EdgeType) -> List[Edge]:
        """Get all edges of a specific type."""
        return [e for e in self.edges if e.edge_type == edge_type]
    
    def get_outgoing_edges(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[Edge]:
        """Get all edges originating from a node."""
        edges = [e for e in self.edges if e.source_id == node_id]
        if edge_type:
            edges = [e for e in edges if e.edge_type == edge_type]
        return edges
    
    def get_incoming_edges(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[Edge]:
        """Get all edges pointing to a node."""
        edges = [e for e in self.edges if e.target_id == node_id]
        if edge_type:
            edges = [e for e in edges if e.edge_type == edge_type]
        return edges
    
    def get_neighbors(self, node_id: str, edge_type: Optional[EdgeType] = None) -> List[DocumentNode]:
        """Get all neighboring nodes connected by edges."""
        outgoing = self.get_outgoing_edges(node_id, edge_type)
        neighbors = []
        for edge in outgoing:
            neighbor = self.get_node(edge.target_id)
            if neighbor:
                neighbors.append(neighbor)
        return neighbors
    
    def get_page_nodes(self, page_num: int) -> List[DocumentNode]:
        """Get all nodes from a specific page."""
        return [
            node for node in self.nodes.values()
            if node.bbox and node.bbox.page == page_num
        ]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "doc_id": self.doc_id,
            "nodes": {nid: node.to_dict() for nid, node in self.nodes.items()},
            "structural_units": {
                uid: unit.to_dict() for uid, unit in self.structural_units.items()
            },
            "structural_root": self.structural_root.to_dict() if self.structural_root else None,
            "edges": [edge.to_dict() for edge in self.edges],
            "num_pages": self.num_pages,
            "source": self.source,
            "metadata": self.metadata,
        }


@dataclass
class DocumentStructure:
    """Complete document structure with metadata."""
    root: DocumentNode
    num_pages: int = 0
    source: str = ""  # Source system (e.g., "azure_di", "google_docai")
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_page_nodes(self, page_num: int) -> List[DocumentNode]:
        """Get all nodes from a specific page."""
        nodes = []
        for node in self.root.get_descendants():
            if node.bbox and node.bbox.page == page_num:
                nodes.append(node)
        return nodes

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "root": self.root.to_dict(),
            "num_pages": self.num_pages,
            "source": self.source,
            "metadata": self.metadata,
        }
