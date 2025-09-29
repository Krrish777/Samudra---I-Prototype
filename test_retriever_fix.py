#!/usr/bin/env python3
"""Test the custom knowledge retriever fix"""

import requests
import json
import time

def test_custom_retriever():
    """Test that the custom knowledge retriever is providing contexts"""
    print("🔧 Testing Custom Knowledge Retriever Fix")
    print("=" * 60)
    
    base_url = "http://localhost:7777"
    
    try:
        print("\n🚀 Testing Enhanced Chat with Context Retrieval...")
        
        chat_data = {
            "message": "What marine temperature measurements are in the dataset?",
            "use_knowledge": True
        }
        
        print(f"📝 Query: {chat_data['message']}")
        print("⏳ Processing (this may take a moment)...")
        
        response = requests.post(
            f"{base_url}/chat", 
            json=chat_data, 
            timeout=90,  # Longer timeout for AI processing
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            
            print("✅ Chat endpoint responded successfully!")
            print(f"📝 Response length: {len(result.get('response', ''))}")
            print(f"🔍 Sources: {len(result.get('sources', []))}")
            print(f"📄 Contexts: {len(result.get('contexts', []))}")
            
            # The key test - do we have contexts now?
            contexts = result.get('contexts', [])
            sources = result.get('sources', [])
            response_text = result.get('response', '')
            
            print(f"\n📊 Results Analysis:")
            print(f"   Sources found: {sources}")
            
            if contexts:
                print(f"🎉 SUCCESS! Found {len(contexts)} contexts")
                print(f"   First context: {contexts[0][:200]}...")
                print(f"✅ Agent now has data to work with!")
            else:
                print("❌ No contexts found - agent still has no data")
                
            # Check if response quality improved
            if any(keyword in response_text.lower() for keyword in ['temperature', 'data', 'marine', 'measurement']):
                print("✅ Response contains relevant marine data terms")
            else:
                print("⚠️  Response may still be generic")
                
            print(f"\n💬 AI Response:")
            print(f"{response_text}")
            
            return len(contexts) > 0
            
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            return False
            
    except requests.exceptions.Timeout:
        print("⏰ Request timed out - AI processing may take longer")
        return False
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Custom Knowledge Retriever Test")
    print("Make sure your server is running: uv run main.py")
    print("=" * 60)
    
    time.sleep(1)  # Brief pause
    success = test_custom_retriever()
    
    print(f"\n{'='*60}")
    if success:
        print("🎉 CUSTOM RETRIEVER WORKING!")
        print("✨ Agent now receives contexts from vector database")
        print("🚀 Chat responses should be much more detailed!")
    else:
        print("❌ Custom retriever needs more work")
        
    print(f"Result: {'PASS ✅' if success else 'FAIL ❌'}")