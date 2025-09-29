#!/usr/bin/env python3
"""Quick test for the parameter fix"""

import requests
import json

def test_parameter_fix():
    """Test that the None parameter issue is fixed"""
    print("🔧 Testing Parameter Fix for Custom Knowledge Retriever")
    print("=" * 60)
    
    base_url = "http://localhost:7777"
    
    try:
        chat_data = {
            "message": "Show me marine data from the dataset",
            "use_knowledge": True
        }
        
        print(f"📝 Query: {chat_data['message']}")
        print("⏳ Testing...")
        
        response = requests.post(
            f"{base_url}/chat", 
            json=chat_data, 
            timeout=30,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            contexts = result.get('contexts', [])
            sources = result.get('sources', [])
            
            print(f"✅ Success! No parameter errors")
            print(f"📄 Contexts: {len(contexts)}")
            print(f"📁 Sources: {len(sources)}")
            
            if contexts:
                print(f"🎉 Knowledge retriever working with {len(contexts)} contexts")
            
            return True
        else:
            print(f"❌ Error {response.status_code}: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Test error: {e}")
        return False

if __name__ == "__main__":
    success = test_parameter_fix()
    print(f"\nResult: {'PASS ✅' if success else 'FAIL ❌'}")