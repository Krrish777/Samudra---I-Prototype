#!/usr/bin/env python3
"""Final comprehensive test for the chat endpoint functionality"""

import requests
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_chat_endpoint():
    """Test the /chat endpoint with the fixes applied"""
    print("🚀 Testing Fixed Chat Endpoint")
    print("=" * 50)
    
    base_url = "http://localhost:7777"
    
    try:
        # Test 1: Check API Status
        print("\n1️⃣ Testing API Status...")
        response = requests.get(f"{base_url}/", timeout=10)
        if response.status_code == 200:
            print("✅ API is running")
        else:
            print(f"❌ API status error: {response.status_code}")
            return False
            
        # Test 2: Test Chat Endpoint
        print("\n2️⃣ Testing Chat Endpoint...")
        chat_data = {
            "message": "What types of marine data are available in the dataset?"
        }
        
        response = requests.post(
            f"{base_url}/chat", 
            json=chat_data, 
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Chat endpoint working!")
            print(f"📝 Response length: {len(result.get('response', ''))}")
            print(f"🔍 Sources found: {len(result.get('sources', []))}")
            print(f"📄 Contexts found: {len(result.get('contexts', []))}")
            
            if result.get('sources'):
                print(f"📚 Source files: {result['sources'][:3]}")  # Show first 3
                
            if result.get('response'):
                print(f"💬 Response preview: {result['response'][:200]}...")
                
            return True
        else:
            print(f"❌ Chat endpoint error: {response.status_code}")
            print(f"Error: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print("❌ Cannot connect to API. Make sure the server is running on port 7777")
        return False
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def test_search_endpoint():
    """Test the /search endpoint"""
    print("\n3️⃣ Testing Search Endpoint...")
    
    base_url = "http://localhost:7777"
    
    try:
        search_data = {"query": "marine temperature data"}
        response = requests.post(f"{base_url}/search", json=search_data, timeout=20)
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Search endpoint working!")
            print(f"📄 Contexts found: {len(result.get('contexts', []))}")
            print(f"📚 Sources found: {len(result.get('sources', []))}")
            return True
        else:
            print(f"❌ Search endpoint error: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Search test failed: {e}")
        return False

if __name__ == "__main__":
    print("🔧 Final Integration Test - Chat & Search Functionality")
    print("=" * 60)
    
    chat_success = test_chat_endpoint()
    search_success = test_search_endpoint()
    
    print(f"\n{'='*60}")
    if chat_success and search_success:
        print("🎉 ALL TESTS PASSED! Your application is working correctly!")
        print("✨ The 'name' errors have been resolved")
        print("🚀 Chat functionality is fully operational")
    else:
        print("❌ Some tests failed. Check the output above for details.")
        
    print(f"\nChat Test: {'PASS ✅' if chat_success else 'FAIL ❌'}")
    print(f"Search Test: {'PASS ✅' if search_success else 'FAIL ❌'}")