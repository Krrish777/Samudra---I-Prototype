#!/usr/bin/env python3
"""
Test script to verify search functionality and Knowledge.search() method
"""
import sys
import os
import logging
import requests
import json
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_api_endpoints():
    """Test all API endpoints to ensure they're working correctly."""
    base_url = "http://localhost:7777"
    
    print("🧪 Testing Samudra Marine Data API endpoints...")
    print("=" * 60)
    
    # Test 1: API Status
    try:
        response = requests.get(f"{base_url}/api/status", timeout=10)
        print(f"✅ API Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"   Version: {data.get('version', 'Unknown')}")
            print(f"   Status: {data.get('status', 'Unknown')}")
    except Exception as e:
        print(f"❌ API Status failed: {e}")
        return False
    
    # Test 2: Collections endpoint
    try:
        response = requests.get(f"{base_url}/collections", timeout=10)
        print(f"✅ Collections: {response.status_code}")
        if response.status_code == 200:
            collections = response.json()
            print(f"   Available collections: {len(collections.get('collections', []))}")
            for collection in collections.get('collections', []):
                print(f"   - {collection}")
    except Exception as e:
        print(f"❌ Collections failed: {e}")
    
    # Test 3: Knowledge info endpoint
    try:
        response = requests.get(f"{base_url}/knowledge/info", timeout=10)
        print(f"✅ Knowledge Info: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"   Vector DB Status: {data.get('vector_db_status', 'Unknown')}")
            print(f"   Total Documents: {data.get('total_documents', 'Unknown')}")
    except Exception as e:
        print(f"❌ Knowledge Info failed: {e}")
    
    # Test 4: Search endpoint
    try:
        search_payload = {
            "query": "marine temperature data",
            "top_k": 3
        }
        response = requests.post(f"{base_url}/search", 
                               json=search_payload, 
                               timeout=15)
        print(f"✅ Search: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"   Query: {data.get('query', 'N/A')}")
            print(f"   Contexts found: {len(data.get('contexts', []))}")
            print(f"   Sources: {len(data.get('sources', []))}")
            if data.get('contexts'):
                print(f"   First context preview: {data['contexts'][0][:100]}...")
    except Exception as e:
        print(f"❌ Search failed: {e}")
    
    # Test 5: Chat endpoint (main functionality)
    try:
        chat_payload = {
            "message": "What kind of marine data is available?",
            "use_knowledge": True
        }
        response = requests.post(f"{base_url}/chat", 
                               json=chat_payload, 
                               timeout=30)
        print(f"✅ Chat: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"   Response length: {len(data.get('response', ''))}")
            print(f"   Sources found: {len(data.get('sources', []))}")
            print(f"   Sources: {data.get('sources', [])}")
            if data.get('response'):
                print(f"   Response preview: {data['response'][:150]}...")
    except Exception as e:
        print(f"❌ Chat failed: {e}")
    
    # Test 6: Ingestion status
    try:
        response = requests.get(f"{base_url}/ingestion/status", timeout=10)
        print(f"✅ Ingestion Status: {response.status_code}")
        if response.status_code == 200:
            data = response.json()
            print(f"   Status: {data}")
    except Exception as e:
        print(f"❌ Ingestion Status failed: {e}")
    
    print("=" * 60)
    print("🔬 Test completed! Check the results above.")
    return True

def test_knowledge_search_specifically():
    """Test the Knowledge.search() method specifically for the reported error."""
    print("\n🔍 Testing Knowledge.search() method specifically...")
    print("=" * 60)
    
    try:
        # Import the knowledge base to test it directly
        sys.path.append(os.getcwd())
        from main import knowledge_base, embedder
        
        # Test direct knowledge base search
        print("Testing direct knowledge_base.search() method...")
        
        test_query = "marine temperature"
        print(f"Query: {test_query}")
        
        # Test the search method without limit parameter
        try:
            results = knowledge_base.search(test_query)
            print(f"✅ Knowledge.search() succeeded")
            print(f"   Results type: {type(results)}")
            print(f"   Number of results: {len(results) if results else 0}")
            
            if results:
                for i, result in enumerate(results[:3]):  # Show first 3 results
                    print(f"   Result {i+1}:")
                    print(f"     Type: {type(result)}")
                    print(f"     Attributes: {dir(result)}")
                    # Try to extract content preview
                    if hasattr(result, 'content'):
                        content_preview = result.content[:100] if result.content else "No content"
                        print(f"     Content preview: {content_preview}...")
                    if hasattr(result, 'metadata'):
                        print(f"     Metadata: {result.metadata}")
                        
        except Exception as search_error:
            print(f"❌ Knowledge.search() failed: {search_error}")
            print(f"   Error type: {type(search_error)}")
            
        # Test vector DB search method for comparison
        print("\nTesting vector_db.search() method...")
        try:
            from main import vector_db
            query_embedding = embedder.get_embedding(test_query)
            if query_embedding:
                vector_results = vector_db.search(query_embedding, top_k=3)
                print(f"✅ vector_db.search() succeeded")
                print(f"   Results: {type(vector_results)}")
                if vector_results:
                    print(f"   Keys: {vector_results.keys() if hasattr(vector_results, 'keys') else 'No keys'}")
        except Exception as vector_error:
            print(f"❌ vector_db.search() failed: {vector_error}")
            
    except Exception as e:
        print(f"❌ Could not import or test knowledge base: {e}")
    
    print("=" * 60)

if __name__ == "__main__":
    print("🚀 Starting Samudra API and Knowledge Search Tests")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # First test the API endpoints
    api_success = test_api_endpoints()
    
    # Then test the knowledge search specifically
    test_knowledge_search_specifically()
    
    print(f"\n🏁 All tests completed at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("If you see any ❌ errors above, those need to be addressed.")
    print("If you see ✅ for all tests, your search functionality is working correctly!")