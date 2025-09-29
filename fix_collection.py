#!/usr/bin/env python3
"""Fix Qdrant collection dimension issues."""

import logging
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import uuid

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def inspect_and_fix_collection():
    """Inspect the current collection and fix dimension issues."""
    
    client = QdrantClient("localhost", port=6333)
    collection_name = "marine_data_knowledge"
    
    try:
        # Get collection info
        logger.info(f"Inspecting collection '{collection_name}'...")
        collection_info = client.get_collection(collection_name)
        
        logger.info(f"Collection points count: {collection_info.points_count}")
        logger.info(f"Collection config: {collection_info.config}")
        
        # Check vector configuration
        if hasattr(collection_info.config, 'params') and hasattr(collection_info.config.params, 'vectors'):
            vectors_config = collection_info.config.params.vectors
            if isinstance(vectors_config, dict):
                for name, config in vectors_config.items():
                    logger.info(f"Vector '{name}': size={config.size}, distance={config.distance}")
            else:
                logger.info(f"Default vector: size={vectors_config.size}, distance={vectors_config.distance}")
        
        # Try to get a few sample points to check their dimensions
        logger.info("Checking sample points...")
        try:
            points, _ = client.scroll(
                collection_name=collection_name,
                limit=3,
                with_vectors=True
            )
            
            for i, point in enumerate(points):
                if hasattr(point, 'vector') and point.vector:
                    if isinstance(point.vector, dict):
                        for name, vector in point.vector.items():
                            logger.info(f"Sample point {i+1} vector '{name}': dimension={len(vector)}")
                    else:
                        logger.info(f"Sample point {i+1} vector: dimension={len(point.vector)}")
                        
        except Exception as e:
            logger.error(f"Could not retrieve sample points: {e}")
        
        # Initialize embedder to get correct dimensions
        logger.info("Initializing SentenceTransformer to get correct dimensions...")
        embedder = SentenceTransformer('all-MiniLM-L6-v2')
        test_embedding = embedder.encode("test")
        correct_dim = len(test_embedding)
        logger.info(f"SentenceTransformer embedding dimension: {correct_dim}")
        
        # Decision: recreate collection with correct dimensions
        logger.info("Recreating collection with correct dimensions...")
        
        # Delete existing collection
        logger.info(f"Deleting existing collection '{collection_name}'...")
        client.delete_collection(collection_name)
        
        # Create new collection with correct dimensions
        logger.info(f"Creating new collection '{collection_name}' with {correct_dim} dimensions...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=correct_dim, distance=Distance.COSINE),
        )
        
        # Verify new collection
        new_collection_info = client.get_collection(collection_name)
        logger.info(f"New collection created - Points: {new_collection_info.points_count}")
        
        # Test with a sample vector
        logger.info("Testing new collection with sample vector...")
        sample_text = "This is a test marine data entry about ocean temperature."
        sample_vector = embedder.encode(sample_text).tolist()
        
        test_point = PointStruct(
            id=str(uuid.uuid4()),
            vector=sample_vector,
            payload={"text": sample_text, "source": "test"}
        )
        
        client.upsert(
            collection_name=collection_name,
            points=[test_point]
        )
        
        # Test search
        logger.info("Testing search with new collection...")
        search_results = client.search(
            collection_name=collection_name,
            query_vector=sample_vector,
            limit=1
        )
        
        logger.info(f"Search test successful! Found {len(search_results)} results")
        
        # Remove test point
        client.delete(
            collection_name=collection_name,
            points_selector=[test_point.id]
        )
        
        logger.info("✅ Collection recreated successfully with correct dimensions!")
        logger.info("🔄 Now run the auto-ingester to populate the collection with data")
        
    except Exception as e:
        logger.error(f"Error inspecting/fixing collection: {e}")
        raise

if __name__ == "__main__":
    inspect_and_fix_collection()