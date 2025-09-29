#!/usr/bin/env python3
"""Check collection status and test search."""

import logging
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_collection_status():
    """Check the collection status after auto-ingestion."""
    
    client = QdrantClient("localhost", port=6333)
    collection_name = "marine_data_knowledge"
    
    try:
        # Get collection info
        collection_info = client.get_collection(collection_name)
        points_count = collection_info.points_count
        
        logger.info(f"Collection '{collection_name}' status:")
        logger.info(f"  Points count: {points_count}")
        logger.info(f"  Vector size: {collection_info.config.params.vectors.size}")
        logger.info(f"  Distance metric: {collection_info.config.params.vectors.distance}")
        
        if points_count > 0:
            logger.info("✅ Collection has data, testing search...")
            
            # Initialize embedder
            embedder = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Test search
            test_queries = [
                "ocean temperature data",
                "salinity measurements", 
                "marine species information"
            ]
            
            for query in test_queries:
                logger.info(f"\nTesting query: '{query}'")
                
                # Generate embedding
                query_vector = embedder.encode(query).tolist()
                
                # Search
                results = client.query_points(
                    collection_name=collection_name,
                    query=query_vector,
                    limit=3,
                    with_payload=True
                )
                
                logger.info(f"Found {len(results.points)} results")
                
                for i, point in enumerate(results.points):
                    payload = point.payload or {}
                    text = payload.get('text', 'No text')[:100]
                    source = payload.get('source', 'Unknown')
                    score = point.score
                    
                    logger.info(f"  Result {i+1}: score={score:.3f}, source='{source}'")
                    logger.info(f"    Text: {text}...")
                
                if not results.points:
                    logger.warning(f"No results found for query: '{query}'")
                    
        else:
            logger.warning("❌ Collection is empty! Auto-ingester may have failed.")
            
    except Exception as e:
        logger.error(f"Error checking collection: {e}")

if __name__ == "__main__":
    check_collection_status()