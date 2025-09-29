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
            # Check collection has points
            collection_info = self.client.get_collection(self.collection)
            points_count = collection_info.points_count
            logger.info(f"Collection '{self.collection}' has {points_count} points")
            
            if points_count == 0:
                logger.warning(f"Collection '{self.collection}' is empty!")
                return {"contexts": [], "sources": []}
            
            results = self.client.search(
                collection_name=self.collection,
                query_vector=query_vector,
                with_payload=True,
                limit=min(top_k, points_count),  # Don't search for more than available
                score_threshold=0.1  # Add minimum similarity threshold
            )
            
            contexts = []
            sources = set()
            
            logger.info(f"Raw search returned {len(results)} results")
            
            # Debug: Print result structure for the first result
            if results and logger.isEnabledFor(logging.DEBUG):
                first_result = results[0]
                logger.debug(f"First result type: {type(first_result)}")
                logger.debug(f"First result attributes: {dir(first_result)}")
                if hasattr(first_result, '__dict__'):
                    logger.debug(f"First result __dict__: {first_result.__dict__}")
            
            for i, result in enumerate(results):
                try:
                    # Handle different ways to access payload and score
                    if hasattr(result, 'payload'):
                        payload = result.payload or {}
                    elif hasattr(result, 'dict') and callable(result.dict):
                        result_dict = result.dict()
                        payload = result_dict.get('payload', {})
                    else:
                        payload = {}
                    
                    text = payload.get('text', '')
                    source = payload.get('source', f'Unknown_{i}')
                    
                    # Handle score access safely
                    if hasattr(result, 'score'):
                        score = result.score
                    elif hasattr(result, 'dict') and callable(result.dict):
                        score = result.dict().get('score', 0.0)
                    else:
                        score = 0.0
                    
                    logger.debug(f"Result {i+1}: score={score:.3f}, source='{source}', text_length={len(text)}")
                    
                    if text and len(text.strip()) > 10:  # Only include meaningful text
                        contexts.append(text)
                        if source and source != f'Unknown_{i}':
                            sources.add(source)
                            
                except Exception as result_error:
                    logger.warning(f"Error processing result {i}: {result_error}")
                    # Try to extract at least some data
                    try:
                        text = str(getattr(result, 'text', ''))
                        if text and len(text.strip()) > 10:
                            contexts.append(text)
                            sources.add(f'Unknown_result_{i}')
                    except:
                        logger.warning(f"Could not extract any data from result {i}")
                        continue
            
            logger.info(f"Search completed: {len(contexts)} contexts from {len(sources)} sources")
            
            if not contexts:
                logger.warning("No relevant contexts found - check if data was properly ingested")
            
            return {"contexts": contexts, "sources": list(sources)}
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise