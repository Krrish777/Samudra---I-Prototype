#!/usr/bin/env python3
"""
Quick test to verify the chat endpoint is working without the 'name' error
"""
import requests
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_chat_endpoint():
    """Test the /chat endpoint to ensure the name error is fixed."""
    
    base_url = "http://localhost:7777"
    
    print("🚀 Testing Chat Endpoint Fix")
    print("=" * 40)
    
    # Test chat endpoint with a marine data query
    try:
        chat_payload = {
            "message": "What types of marine data are available in the dataset?",
            "use_knowledge": True
        }
        
        print(f"Sending chat request: {chat_payload['message']}")
        response = requests.post(f"{base_url}/chat", 
                               json=chat_payload, 
                               timeout=30)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Chat endpoint works successfully!")
            print(f"   Response length: {len(data.get('response', ''))}")
            print(f"   Sources found: {len(data.get('sources', []))}")
            print(f"   Sources: {data.get('sources', [])}")
            if data.get('response'):
                print(f"   Response preview: {data['response'][:200]}...")
            return True
        else:
            print(f"❌ Chat endpoint failed with status {response.status_code}")
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Chat endpoint error: {e}")
        return False

def test_search_endpoint():
    """Test the /search endpoint as a comparison."""
    
    base_url = "http://localhost:7777"
    
    print("\n🔍 Testing Search Endpoint for Comparison")
    print("=" * 40)
    
    try:
        search_payload = {
            "query": "marine temperature salinity depth",
            "top_k": 3
        }
        
        print(f"Sending search request: {search_payload['query']}")
        response = requests.post(f"{base_url}/search", 
                               json=search_payload, 
                               timeout=15)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print("✅ Search endpoint works successfully!")
            print(f"   Contexts found: {len(data.get('contexts', []))}")
            print(f"   Sources found: {len(data.get('sources', []))}")
            print(f"   Sources: {data.get('sources', [])}")
            if data.get('contexts'):
                print(f"   First context preview: {data['contexts'][0][:150]}...")
            return True
        else:
            print(f"❌ Search endpoint failed with status {response.status_code}")
            print(f"   Error: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Search endpoint error: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Testing Fixed Chat and Search Functionality")
    print(f"Time: {__import__('time').strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Test both endpoints
    search_success = test_search_endpoint()
    chat_success = test_chat_endpoint()
    
    print("\n" + "=" * 50)
    print("📋 Test Summary:")
    print(f"   Search Endpoint: {'✅ PASS' if search_success else '❌ FAIL'}")
    print(f"   Chat Endpoint:   {'✅ PASS' if chat_success else '❌ FAIL'}")
    
    if chat_success and search_success:
        print("\n🎉 All tests passed! The 'name' error has been fixed.")
    else:
        print("\n⚠️  Some tests failed. Check the error messages above.")
    
    print(f"\n🏁 Test completed at {__import__('time').strftime('%Y-%m-%d %H:%M:%S')}")