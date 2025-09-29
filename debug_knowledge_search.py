#!/usr/bin/env python3

"""
Debug script to understand Knowledge.search() behavior and fix 'name' attribute error
"""

import sys
import logging
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.qdrant import Qdrant
from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder

# Configure logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def debug_knowledge_search():
    """Debug the Knowledge.search() method to understand the 'name' error"""
    
    try:
        print("🔍 Debugging Knowledge.search() method...")
        print("=" * 60)
        
        # Initialize embedder (same as main.py)
        embedder = SentenceTransformerEmbedder(
            id="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        # Initialize knowledge base (same as main.py)
        knowledge_base = Knowledge(
            vector_db=Qdrant(
                collection="marine_data_knowledge",
                url="http://localhost:6333",
                embedder=embedder
            )
        )
        
        print("✅ Knowledge base initialized")
        
        # Test the search method with detailed error handling
        query = "marine temperature data"
        print(f"\n🔍 Testing search for: '{query}'")
        
        try:
            # Call the search method and catch any internal errors
            results = knowledge_base.search(query)
            print(f"✅ Knowledge.search() completed without throwing exception")
            print(f"   Results type: {type(results)}")
            print(f"   Results length: {len(results) if hasattr(results, '__len__') else 'N/A'}")
            
            # Examine the structure of results
            if results:
                print(f"\n📋 First result analysis:")
                first_result = results[0]
                print(f"   Type: {type(first_result)}")
                print(f"   Dir: {dir(first_result)}")
                
                # Try to access common attributes safely
                for attr in ['name', 'source', 'metadata', 'payload', 'content', 'text']:
                    try:
                        if hasattr(first_result, attr):
                            value = getattr(first_result, attr)
                            print(f"   {attr}: {type(value)} = {str(value)[:100]}...")
                        else:
                            print(f"   {attr}: Not found")
                    except Exception as e:
                        print(f"   {attr}: Error accessing - {e}")
            else:
                print("   No results returned")
                
        except Exception as search_error:
            print(f"❌ Knowledge.search() failed: {search_error}")
            print(f"   Error type: {type(search_error)}")
            import traceback
            traceback.print_exc()
            
        # Also test the vector_db.search directly for comparison
        print(f"\n🔍 Testing vector_db.search() for comparison...")
        try:
            vector_results = knowledge_base.vector_db.search(query, limit=3)
            print(f"✅ vector_db.search() completed")
            print(f"   Results type: {type(vector_results)}")
            if isinstance(vector_results, dict):
                print(f"   Keys: {vector_results.keys()}")
            
        except Exception as vector_error:
            print(f"❌ vector_db.search() failed: {vector_error}")
            
    except Exception as e:
        print(f"❌ Setup failed: {e}")
        import traceback
        traceback.print_exc()
        return False
        
    return True

if __name__ == "__main__":
    success = debug_knowledge_search()
    if success:
        print("\n✅ Debug completed successfully")
    else:
        print("\n❌ Debug failed")
        sys.exit(1)