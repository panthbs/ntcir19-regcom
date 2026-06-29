"""Multi-Hypothesis Beam Stitching (MHBS) algorithm.

Implements the research methodology's core contribution: a beam search-based
approach to cross-page entity stitching with multi-component scoring.
"""

from typing import List, Optional, Tuple, Dict
from dataclasses import dataclass, field
import math

from ..models import (
    DocumentNode,
    DocumentGraph,
    Edge,
    EdgeType,
    NodeType,
    StructuralUnit,
)


@dataclass
class StitchingHypothesis:
    """A hypothesis in the beam search for cross-page stitching.
    
    Represents a potential stitching configuration with its cumulative score.
    """
    # Links: (tail_node_id, head_node_id, edge_type, score)
    links: List[Tuple[str, str, EdgeType, float]] = field(default_factory=list)
    cumulative_score: float = 0.0
    
    def add_link(
        self,
        tail_id: str,
        head_id: str,
        edge_type: EdgeType,
        score: float,
    ) -> "StitchingHypothesis":
        """Create new hypothesis with added link."""
        new_hyp = StitchingHypothesis(
            links=self.links.copy() + [(tail_id, head_id, edge_type, score)],
            cumulative_score=self.cumulative_score + score,
        )
        return new_hyp


@dataclass
class StitchingCandidate:
    """A candidate pair for cross-page stitching."""
    tail_node_id: str
    head_node_id: str
    edge_type: EdgeType
    score: float
    score_components: Dict[str, float] = field(default_factory=dict)


class MHBStitcher:
    """Multi-Hypothesis Beam Search Stitcher.
    
    Implements Algorithm from research methodology:
    1. Candidate Generation: Extract k tail/head blocks at page boundaries
    2. Scoring: Compute visual + semantic + spatial similarity
    3. Beam Search: Maintain top-B hypotheses, select best configuration
    """
    
    def __init__(
        self,
        beam_size: int = 3,
        k_candidates: int = 3,
        alpha: float = 0.3,  # Visual weight
        beta: float = 0.5,   # Semantic weight
        gamma: float = 0.2,  # Spatial weight
        min_score_threshold: float = 0.3,
    ):
        """Initialize MHBS stitcher.
        
        Args:
            beam_size: Number of hypotheses to maintain (B in paper)
            k_candidates: Number of tail/head blocks to consider
            alpha: Weight for visual similarity
            beta: Weight for semantic similarity
            gamma: Weight for spatial similarity
            min_score_threshold: Minimum score to consider a link
        """
        self.beam_size = beam_size
        self.k_candidates = k_candidates
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.min_score_threshold = min_score_threshold
    
    def stitch_document(
        self,
        doc_graph: DocumentGraph,
        pages: List[DocumentNode],
    ) -> DocumentGraph:
        """Apply MHBS to entire document.
        
        Args:
            doc_graph: Document graph with nodes
            pages: List of page nodes
            
        Returns:
            Updated document graph with cross-page edges
        """
        # Process each page boundary
        for i in range(len(pages) - 1):
            curr_page = pages[i]
            next_page = pages[i + 1]
            
            # Extract candidates
            candidates = self._generate_candidates(
                doc_graph, curr_page, next_page
            )
            
            # Run beam search
            best_hypothesis = self._beam_search(candidates)
            
            # Apply best hypothesis to graph
            for tail_id, head_id, edge_type, score in best_hypothesis.links:
                edge = Edge(
                    source_id=tail_id,
                    target_id=head_id,
                    edge_type=edge_type,
                    confidence=score,
                    metadata={"method": "mhbs"},
                )
                doc_graph.add_edge(edge)
        
        return doc_graph
    
    def _generate_candidates(
        self,
        doc_graph: DocumentGraph,
        curr_page: DocumentNode,
        next_page: DocumentNode,
    ) -> List[StitchingCandidate]:
        """Phase 2.1: Candidate Generation.
        
        Extract k tail blocks from current page and k head blocks from next page.
        Generate all possible pairs and score them.
        
        Args:
            doc_graph: Document graph
            curr_page: Current page
            next_page: Next page
            
        Returns:
            List of candidate pairs with scores
        """
        # Extract tail blocks (bottom k from current page)
        tail_blocks = self._extract_tail_blocks(curr_page, self.k_candidates)
        
        # Extract head blocks (top k from next page)
        head_blocks = self._extract_head_blocks(next_page, self.k_candidates)
        
        # Generate candidates
        candidates = []
        for tail in tail_blocks:
            for head in head_blocks:
                # Determine edge type
                edge_type = self._determine_edge_type(tail, head)
                
                # Score this candidate
                score, components = self._score_candidate(
                    doc_graph, tail, head, edge_type
                )
                
                if score >= self.min_score_threshold:
                    candidates.append(StitchingCandidate(
                        tail_node_id=tail.node_id,
                        head_node_id=head.node_id,
                        edge_type=edge_type,
                        score=score,
                        score_components=components,
                    ))
        
        # Sort by score descending
        candidates.sort(key=lambda c: c.score, reverse=True)
        
        return candidates
    
    def _extract_tail_blocks(
        self, page: DocumentNode, k: int
    ) -> List[DocumentNode]:
        """Extract bottom k content blocks from page.
        
        Args:
            page: Page node
            k: Number of blocks to extract
            
        Returns:
            List of tail blocks sorted by y position (bottom to top)
        """
        # Get all content blocks (filter out headers/footers)
        content_blocks = [
            child for child in page.children
            if child.node_type in [
                NodeType.PARAGRAPH,
                NodeType.TEXT_BLOCK,
                NodeType.TABLE,
                NodeType.LIST,
            ]
        ]
        
        # Sort by y position (bottom-most first)
        content_blocks.sort(
            key=lambda n: n.bbox.y2 if n.bbox else 0.0,
            reverse=True
        )
        
        return content_blocks[:k]
    
    def _extract_head_blocks(
        self, page: DocumentNode, k: int
    ) -> List[DocumentNode]:
        """Extract top k content blocks from page.
        
        Args:
            page: Page node
            k: Number of blocks to extract
            
        Returns:
            List of head blocks sorted by y position (top to bottom)
        """
        # Get all content blocks
        content_blocks = [
            child for child in page.children
            if child.node_type in [
                NodeType.PARAGRAPH,
                NodeType.TEXT_BLOCK,
                NodeType.TABLE,
                NodeType.LIST,
            ]
        ]
        
        # Sort by y position (top-most first)
        content_blocks.sort(
            key=lambda n: n.bbox.y if n.bbox else 1.0
        )
        
        return content_blocks[:k]
    
    def _determine_edge_type(
        self, tail: DocumentNode, head: DocumentNode
    ) -> EdgeType:
        """Determine appropriate edge type for this candidate pair.
        
        Args:
            tail: Tail node
            head: Head node
            
        Returns:
            EdgeType for this connection
        """
        # If both are tables, likely SAME_AS (split table)
        if tail.node_type == NodeType.TABLE and head.node_type == NodeType.TABLE:
            return EdgeType.SAME_AS
        
        # Otherwise, likely CONTINUES_TO (flow continuation)
        return EdgeType.CONTINUES_TO
    
    def _score_candidate(
        self,
        doc_graph: DocumentGraph,
        tail: DocumentNode,
        head: DocumentNode,
        edge_type: EdgeType,
    ) -> Tuple[float, Dict[str, float]]:
        """Phase 2.2: Scoring.
        
        Compute stitching score as weighted combination:
        Score = α·S_visual + β·S_semantic + γ·S_spatial
        
        Args:
            doc_graph: Document graph
            tail: Tail node
            head: Head node
            edge_type: Proposed edge type
            
        Returns:
            (total_score, score_components dict)
        """
        # Compute individual scores
        s_visual = self._visual_similarity(tail, head)
        s_semantic = self._semantic_similarity(tail, head)
        s_spatial = self._spatial_alignment(tail, head)
        
        # Weighted combination
        total = (
            self.alpha * s_visual +
            self.beta * s_semantic +
            self.gamma * s_spatial
        )
        
        components = {
            "visual": s_visual,
            "semantic": s_semantic,
            "spatial": s_spatial,
        }
        
        return total, components
    
    def _visual_similarity(
        self, tail: DocumentNode, head: DocumentNode
    ) -> float:
        """Compute visual similarity (font, style, formatting).
        
        S_visual = cosine(StyleVector_tail, StyleVector_head)
        
        Args:
            tail: Tail node
            head: Head node
            
        Returns:
            Similarity score [0, 1]
        """
        if not tail.style or not head.style:
            return 0.5  # Neutral score if no style info
        
        # Convert styles to vectors
        v1 = tail.style.to_vector()
        v2 = head.style.to_vector()
        
        # Cosine similarity
        return self._cosine_similarity(v1, v2)
    
    def _semantic_similarity(
        self, tail: DocumentNode, head: DocumentNode
    ) -> float:
        """Compute semantic similarity (embedding-based).
        
        S_semantic = cosine(Embedding_tail, Embedding_head)
        
        Args:
            tail: Tail node
            head: Head node
            
        Returns:
            Similarity score [0, 1]
        """
        if not tail.embedding or not head.embedding:
            # Fallback: simple text-based heuristic
            # Check if head text looks like a continuation
            tail_text = tail.text.strip()
            head_text = head.text.strip()
            
            if not tail_text or not head_text:
                return 0.3
            
            # Heuristics
            score = 0.5
            
            # Bonus if tail doesn't end with punctuation
            if tail_text and tail_text[-1] not in '.!?:':
                score += 0.2
            
            # Bonus if head starts with lowercase
            if head_text and head_text[0].islower():
                score += 0.3
            
            return min(score, 1.0)
        
        # Use embeddings
        return self._cosine_similarity(tail.embedding, head.embedding)
    
    def _spatial_alignment(
        self, tail: DocumentNode, head: DocumentNode
    ) -> float:
        """Compute spatial alignment (horizontal position consistency).
        
        S_spatial = 1 - |x_center_tail - x_center_head| / page_width
        
        Args:
            tail: Tail node
            head: Head node
            
        Returns:
            Alignment score [0, 1]
        """
        if not tail.bbox or not head.bbox:
            return 0.5
        
        # Compute horizontal center difference
        x_diff = abs(tail.bbox.center_x - head.bbox.center_x)
        
        # Normalize by page width (assuming normalized coords [0, 1])
        score = 1.0 - x_diff
        
        return max(0.0, min(1.0, score))
    
    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """Compute cosine similarity between two vectors.
        
        Args:
            v1: First vector
            v2: Second vector
            
        Returns:
            Cosine similarity [-1, 1], normalized to [0, 1]
        """
        if len(v1) != len(v2):
            return 0.0
        
        # Dot product
        dot = sum(a * b for a, b in zip(v1, v2))
        
        # Magnitudes
        mag1 = math.sqrt(sum(a * a for a in v1))
        mag2 = math.sqrt(sum(b * b for b in v2))
        
        if mag1 == 0 or mag2 == 0:
            return 0.0
        
        cosine = dot / (mag1 * mag2)
        
        # Normalize to [0, 1]
        return (cosine + 1.0) / 2.0
    
    def _beam_search(
        self, candidates: List[StitchingCandidate]
    ) -> StitchingHypothesis:
        """Phase 2.3: Beam Search.
        
        Maintain top-B hypotheses, expand by adding highest-scoring links.
        
        Args:
            candidates: Scored candidate pairs
            
        Returns:
            Best hypothesis
        """
        if not candidates:
            return StitchingHypothesis()
        
        # Initialize beam with empty hypothesis
        beam: List[StitchingHypothesis] = [StitchingHypothesis()]
        
        # Track used nodes to avoid conflicts
        used_tails = set()
        used_heads = set()
        
        # Expand beam
        for candidate in candidates:
            # Skip if nodes already used
            if candidate.tail_node_id in used_tails:
                continue
            if candidate.head_node_id in used_heads:
                continue
            
            # Generate new hypotheses
            new_beam = []
            for hyp in beam:
                # Add this link to hypothesis
                new_hyp = hyp.add_link(
                    candidate.tail_node_id,
                    candidate.head_node_id,
                    candidate.edge_type,
                    candidate.score,
                )
                new_beam.append(new_hyp)
            
            # Also keep hypotheses without this link
            new_beam.extend(beam)
            
            # Sort and prune to beam size
            new_beam.sort(key=lambda h: h.cumulative_score, reverse=True)
            beam = new_beam[:self.beam_size]
            
            # Mark nodes as used (for this iteration)
            used_tails.add(candidate.tail_node_id)
            used_heads.add(candidate.head_node_id)
        
        # Return best hypothesis
        if beam:
            return beam[0]
        
        return StitchingHypothesis()
