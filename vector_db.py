import logging
import time
from typing import List, Dict, Any

from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

logger = logging.getLogger(__name__)

class QdrantStorage:
    def __init__(self, url="http://localhost:6333", collection="marine_data_knowledge", dim=384):
        self.url = url
        self.collection = collection
        self.dim = dim
        
        logger.info(f"Initializing QdrantStorage for collection: {collection}")
        
        try:
            self.client = QdrantClient(url=url, timeout=30)
            
            # Test connection
            collections_info = self.client.get_collections()
            logger.info(f"Connected to Qdrant, found {len(collections_info.collections)} collections")
            
            # Create collection if it doesn't exist
            if not self.client.collection_exists(self.collection):
                logger.info(f"Creating collection '{self.collection}' with {dim} dimensions")
                self.client.create_collection(
                    collection_name=self.collection,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
                )
                logger.info(f"Collection '{self.collection}' created successfully")
            else:
                logger.info(f"Using existing collection '{self.collection}'")
                
                # Verify collection configuration
                collection_info = self.client.get_collection(self.collection)
                actual_dim = collection_info.config.params.vectors.size
                
                if actual_dim != dim:
                    raise ValueError(f"Collection '{self.collection}' has {actual_dim} dimensions, expected {dim}")
                
        except Exception as e:
            logger.error(f"Failed to connect to Qdrant at {url}: {str(e)}")
            raise ConnectionError(f"Cannot connect to Qdrant at {url}. Please ensure Qdrant is running.")

    def upsert(self, ids: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]]):
        """Upsert points to Qdrant."""
        logger.info(f"Upserting {len(ids)} points to collection '{self.collection}'")
        
        # Validate inputs
        if not ids or not vectors or not payloads:
            raise ValueError("IDs, vectors, and payloads cannot be empty")
        
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError("IDs, vectors, and payloads must have the same length")
        
        # Check vector dimensions
        if vectors and len(vectors[0]) != self.dim:
            raise ValueError(f"Vector dimension mismatch: got {len(vectors[0])}, expected {self.dim}")
        
        try:
            points = [
                PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) 
                for i in range(len(ids))
            ]
            
            result = self.client.upsert(collection_name=self.collection, points=points)
            logger.info("Upsert completed successfully")
            return result
            
        except Exception as e:
            logger.error(f"Upsert failed: {str(e)}")
            raise

    def search(self, query_vector: List[float], top_k: int = 5) -> Dict[str, List[str]]:
        """Search for similar vectors."""
        logger.info(f"Searching collection '{self.collection}' for top {top_k} results")
        
        # Validate query vector
        if len(query_vector) != self.dim:
            raise ValueError(f"Query vector dimension mismatch: got {len(query_vector)}, expected {self.dim}")
        
        try:
            results = self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                with_payload=True,
                limit=top_k
            )
            
            contexts = []
            sources = set()
            
            for result in results:
                payload = getattr(result, 'payload', None) or {}
                text = payload.get('text', '')
                source = payload.get('source', '')
                
                if text:
                    contexts.append(text)
                    sources.add(source)
            
            logger.info(f"Search completed, found {len(contexts)} results")
            return {"contexts": contexts, "sources": list(sources)}
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise