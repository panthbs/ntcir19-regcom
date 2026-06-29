"""Embedding manager for efficient computation and caching of embeddings."""

from typing import List, Optional, Dict, Union
import numpy as np
from pathlib import Path
import pickle
import logging

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

from ..models import DocumentNode, DocumentGraph

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """Manage embedding computation and caching for LSR pipeline.
    
    Features:
    - Lazy model loading
    - Batch embedding computation
    - Caching to disk
    - Automatic node attachment
    """
    
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        cache_dir: Optional[Union[str, Path]] = None,
        batch_size: int = 32,
        device: Optional[str] = None,
    ):
        """Initialize embedding manager.
        
        Args:
            model_name: Name of the sentence-transformers model
            cache_dir: Directory for caching embeddings (str or Path)
            batch_size: Batch size for encoding
            device: Device for model ('cuda', 'cpu', or None for auto)
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )
        
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.batch_size = batch_size
        self.device = device
        self._model: Optional[SentenceTransformer] = None
        self._cache: Dict[str, np.ndarray] = {}
        
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            logger.info(f"Model loaded: {self._model.get_sentence_embedding_dimension()} dimensions")
        return self._model
    
    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        return self.model.get_sentence_embedding_dimension()
    
    def encode(
        self,
        texts: Union[str, List[str]],
        use_cache: bool = True,
    ) -> Union[np.ndarray, List[np.ndarray]]:
        """Encode text(s) into embeddings.
        
        Args:
            texts: Single text or list of texts
            use_cache: Whether to use cache
            
        Returns:
            Single embedding or list of embeddings
        """
        single_input = isinstance(texts, str)
        if single_input:
            texts = [texts]
        
        # Check cache
        embeddings = []
        texts_to_encode = []
        indices_to_encode = []
        
        for i, text in enumerate(texts):
            if use_cache and text in self._cache:
                embeddings.append(self._cache[text])
            else:
                embeddings.append(None)
                texts_to_encode.append(text)
                indices_to_encode.append(i)
        
        # Encode missing texts
        if texts_to_encode:
            new_embeddings = self.model.encode(
                texts_to_encode,
                batch_size=self.batch_size,
                show_progress_bar=len(texts_to_encode) > 100,
            )
            
            # Update cache and results
            for idx, text, emb in zip(indices_to_encode, texts_to_encode, new_embeddings):
                embeddings[idx] = emb
                if use_cache:
                    self._cache[text] = emb
        
        if single_input:
            return embeddings[0]
        return embeddings
    
    def embed_nodes(
        self,
        nodes: List[DocumentNode],
        overwrite: bool = False,
        batch_size: Optional[int] = None,
        progress_callback: Optional[callable] = None,
    ) -> None:
        """Compute and attach embeddings to document nodes.
        
        Args:
            nodes: List of document nodes
            overwrite: Whether to overwrite existing embeddings
            batch_size: Batch size for processing (overrides default)
            progress_callback: Optional callback(batch_size: int) called after each batch
        """
        # Filter nodes that need embeddings
        nodes_to_embed = []
        for node in nodes:
            if node.text and node.text.strip():
                if overwrite or not hasattr(node, 'embedding') or node.embedding is None:
                    nodes_to_embed.append(node)
        
        if not nodes_to_embed:
            logger.info("No nodes need embedding computation")
            return
        
        logger.info(f"Computing embeddings for {len(nodes_to_embed)} nodes...")
        
        # Use provided batch size or default
        effective_batch_size = batch_size or self.batch_size
        
        # Process in batches with progress tracking
        for i in range(0, len(nodes_to_embed), effective_batch_size):
            batch_nodes = nodes_to_embed[i:i + effective_batch_size]
            texts = [node.text for node in batch_nodes]
            
            # Compute embeddings for this batch
            embeddings = self.encode(texts, use_cache=True)
            
            # Attach to nodes (convert to list for JSON serialization)
            for node, emb in zip(batch_nodes, embeddings):
                node.embedding = emb.tolist()
            
            # Call progress callback if provided
            if progress_callback:
                progress_callback(len(batch_nodes))
        
        logger.info(f"✓ Embeddings attached to {len(nodes_to_embed)} nodes")
    
    def embed_graph(
        self,
        doc_graph: DocumentGraph,
        node_types: Optional[List[str]] = None,
        overwrite: bool = False,
    ) -> None:
        """Compute embeddings for all nodes in a document graph.
        
        Args:
            doc_graph: Document graph
            node_types: Optional filter by node types (e.g., ['paragraph', 'text_block'])
            overwrite: Whether to overwrite existing embeddings
        """
        # Collect nodes
        nodes = list(doc_graph.nodes.values())
        
        # Filter by type if specified
        if node_types:
            nodes = [n for n in nodes if n.node_type.value in node_types]
        
        # Embed nodes
        self.embed_nodes(nodes, overwrite=overwrite)
    
    def save_cache(self, path: Path) -> None:
        """Save embedding cache to disk.
        
        Args:
            path: Path to save cache
        """
        with open(path, 'wb') as f:
            pickle.dump(self._cache, f)
        logger.info(f"Cache saved: {len(self._cache)} embeddings → {path}")
    
    def load_cache(self, path: Path) -> None:
        """Load embedding cache from disk.
        
        Args:
            path: Path to load cache from
        """
        if not path.exists():
            logger.warning(f"Cache file not found: {path}")
            return
        
        with open(path, 'rb') as f:
            self._cache = pickle.load(f)
        logger.info(f"Cache loaded: {len(self._cache)} embeddings ← {path}")
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("Cache cleared")
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self.model.get_sentence_embedding_dimension()
    
    @property
    def max_seq_length(self) -> int:
        """Get maximum sequence length."""
        return self.model.max_seq_length
