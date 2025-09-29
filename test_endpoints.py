#!/usr/bin/env python3
"""Test the fixed main.py endpoints."""

import requests
import json
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_endpoints():
    """Test the main endpoints to ensure they work correctly."""
    
    base_url = "http://localhost:7777"
    
    # Test 1: Collections endpoint
    logger.info("Testing /collections endpoint...")
    try:
        response = requests.get(f"{base_url}/collections")
        if response.status_code == 200:
            data = response.json()
            logger.info(f"✅ Collections endpoint works: {data}")
        else:
            logger.error(f"❌ Collections endpoint failed: {response.status_code} - {response.text}")
    except Exception as e:
        logger.error(f"❌ Collections endpoint error: {e}")
    
    # Test 2: Search endpoint
    logger.info("Testing /search endpoint...")
    try:
        search_data = {
            "query": "ocean temperature",
            "top_k": 3
        }
        response = requests.post(f"{base_url}/search", json=search_data)
        if response.status_code == 200:
            data = response.json()
            logger.info(f"✅ Search endpoint works: found {len(data.get('contexts', []))} contexts")
        else:
            logger.error(f"❌ Search endpoint failed: {response.status_code} - {response.text}")
    except Exception as e:
        logger.error(f"❌ Search endpoint error: {e}")
    
    # Test 3: Chat endpoint
    logger.info("Testing /chat endpoint...")
    try:
        chat_data = {
            "message": "What is the temperature data in the marine dataset?",
            "use_knowledge": True
        }
        response = requests.post(f"{base_url}/chat", json=chat_data)
        if response.status_code == 200:
            data = response.json()
            logger.info(f"✅ Chat endpoint works: got response with {len(data.get('sources', []))} sources")
        else:
            logger.error(f"❌ Chat endpoint failed: {response.status_code} - {response.text}")
    except Exception as e:
        logger.error(f"❌ Chat endpoint error: {e}")

if __name__ == "__main__":
    test_endpoints()