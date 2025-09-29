#!/usr/bin/env python3
"""Test script to verify vector_db search fix"""

import logging
import sys
from vector_db import QdrantStorage
from data_loader import embed_texts

# Enable debug logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_vector_search():
    print("🔧 Testing vector_db.search() after fix...")
    print("=" * 60)
    
    try:
        # Initialize vector database
        vector_db = QdrantStorage()
        print("✅ Vector database initialized")
        
        # Test search
        query = "marine temperature data"
        query_vector = embed_texts([query])[0]
        
        print(f"🔍 Searching for: '{query}'")
        print(f"Query embedding dimension: {len(query_vector)}")
        
        results = vector_db.search(query_vector, top_k=3)
        
        print("✅ Search completed successfully!")
        print(f"Results type: {type(results)}")
        print(f"Keys: {results.keys() if isinstance(results, dict) else 'Not a dict'}")
        
        if isinstance(results, dict):
            contexts = results.get('contexts', [])
            sources = results.get('sources', [])
            
            print(f"📄 Found {len(contexts)} contexts from {len(sources)} sources")
            
            if contexts:
                print("\nFirst context preview:")
                print(f"  {contexts[0][:200]}...")
            
            if sources:
                print(f"\nSources: {sources}")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_vector_search()
    print(f"\n🏁 Test {'PASSED' if success else 'FAILED'}")
    sys.exit(0 if success else 1)