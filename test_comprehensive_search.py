#!/usr/bin/env python3
"""Comprehensive test for both vector_db and knowledge base search"""

import logging
import sys
from vector_db import QdrantStorage
from data_loader import embed_texts
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.qdrant import Qdrant
from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder

# Enable INFO logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_comprehensive_search():
    print("🚀 Comprehensive Search Test - Vector DB & Knowledge Base")
    print("=" * 70)
    
    try:
        # Test 1: Vector DB Search
        print("\n1️⃣ Testing vector_db.search()...")
        vector_db = QdrantStorage()
        query = "marine temperature data"
        query_vector = embed_texts([query])[0]
        
        vector_results = vector_db.search(query_vector, top_k=3)
        print(f"✅ Vector DB: Found {len(vector_results['contexts'])} contexts from {len(vector_results['sources'])} sources")
        
        # Test 2: Knowledge Base Search
        print("\n2️⃣ Testing knowledge_base.search()...")
        embedder = SentenceTransformerEmbedder(id="sentence-transformers/all-MiniLM-L6-v2")
        
        knowledge_base = Knowledge(
            vector_db=Qdrant(
                collection="marine_data_knowledge",
                url="http://localhost:6333",
                embedder=embedder
            )
        )
        
        kb_results = knowledge_base.search(query)
        print(f"✅ Knowledge Base: Search completed, returned {len(kb_results)} results")
        
        if kb_results:
            print(f"   First result type: {type(kb_results[0])}")
            # Try to safely access result attributes
            first_result = kb_results[0]
            if hasattr(first_result, 'content'):
                print(f"   First result content preview: {first_result.content[:100]}...")
            elif hasattr(first_result, 'text'):
                print(f"   First result text preview: {first_result.text[:100]}...")
            else:
                print(f"   First result: {str(first_result)[:100]}...")
        
        # Test 3: Chat endpoint simulation
        print("\n3️⃣ Testing chat endpoint integration...")
        
        # This simulates what happens in the /chat endpoint
        chat_query = "What types of marine data are available?"
        
        # Vector search (working)
        chat_vector = embed_texts([chat_query])[0]
        vector_contexts = vector_db.search(chat_vector, top_k=3)
        print(f"✅ Chat Vector Search: {len(vector_contexts['contexts'])} contexts")
        
        # Knowledge base search (should work now)
        kb_contexts = knowledge_base.search(chat_query)
        print(f"✅ Chat Knowledge Search: {len(kb_contexts)} results")
        
        print(f"\n🎉 All tests completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_comprehensive_search()
    print(f"\n{'='*70}")
    print(f"🏁 Comprehensive Test {'PASSED ✅' if success else 'FAILED ❌'}")
    
    if success:
        print("🚀 Your search functionality is working correctly!")
        print("📝 You can now run your FastAPI server and chat should work without errors.")
    
    sys.exit(0 if success else 1)