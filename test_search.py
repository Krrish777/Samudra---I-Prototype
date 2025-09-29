#!/usr/bin/env python3
"""Test vector database search functionality."""

import logging
from vector_db import QdrantHandler
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_search():
    """Test the vector database search functionality."""
    
    # Initialize components
    logger.info("Initializing SentenceTransformer embedder...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    logger.info("Initializing Qdrant handler...")
    vector_db = QdrantHandler(collection="marine_data_knowledge", dim=384)
    
    # Test queries
    test_queries = [
        "What is the temperature of ocean water?",
        "Marine biology and fish species",
        "Salinity levels in different ocean regions",
        "Deep sea exploration data",
        "Coral reef ecosystems"
    ]
    
    for query in test_queries:
        logger.info(f"\n{'='*50}")
        logger.info(f"Testing query: '{query}'")
        logger.info(f"{'='*50}")
        
        try:
            # Generate embedding
            logger.info("Generating query embedding...")
            query_embedding = embedder.encode(query).tolist()
            logger.info(f"Query embedding dimension: {len(query_embedding)}")
            
            # Search vector database
            logger.info("Searching vector database...")
            results = vector_db.search(query_embedding, top_k=3)
            
            contexts = results.get('contexts', [])
            sources = results.get('sources', [])
            
            logger.info(f"Found {len(contexts)} contexts from {len(sources)} sources")
            
            if contexts:
                for i, context in enumerate(contexts[:2]):  # Show first 2 results
                    logger.info(f"\nContext {i+1} (first 200 chars):")
                    logger.info(f"'{context[:200]}...'")
                
                logger.info(f"\nSources: {sources}")
            else:
                logger.warning("No contexts found!")
                
        except Exception as e:
            logger.error(f"Error during search: {str(e)}")
    
    logger.info(f"\n{'='*50}")
    logger.info("Search test completed")

if __name__ == "__main__":
    test_search()