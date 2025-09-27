#!/usr/bin/env python3
"""
Test script for Google Imagen API connectivity
"""

import os
import asyncio
import logging
from pathlib import Path
import sys
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

# Import our agent
from google_imagen_agent import create_google_imagen_agent

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

async def test_imagen_api():
    """Test Google Imagen API connectivity and functionality."""
    
    # Check environment variables
    logger.info("🔍 Checking environment variables...")
    gemini_key = os.getenv("GEMINI_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")
    
    if gemini_key:
        logger.info(f"✅ GEMINI_API_KEY found: {gemini_key[:10]}...")
    if google_key:
        logger.info(f"✅ GOOGLE_API_KEY found: {google_key[:10]}...")
    
    if not gemini_key and not google_key:
        logger.error("❌ No API keys found! Please set GEMINI_API_KEY or GOOGLE_API_KEY")
        return
    
    try:
        # Create agent
        logger.info("🚀 Creating Google Imagen agent...")
        agent = create_google_imagen_agent()
        
        if not agent:
            logger.error("❌ Failed to create Google Imagen agent")
            return
        
        logger.info("✅ Google Imagen agent created successfully")
        
        # Test visualization detection
        test_message = "Show me temperature trends from ocean data"
        is_viz_request = agent.detect_visualization_request(test_message)
        logger.info(f"🔍 Visualization detection for '{test_message}': {is_viz_request}")
        
        if is_viz_request:
            # Test with mock RAG sources
            mock_rag_sources = [
                "argo_metadata_cleaned_20250923_111635.csv",
                "cleaned_1900122_000.csv"
            ]
            
            logger.info(f"🎨 Testing image generation with mock sources: {mock_rag_sources}")
            
            # Call the agent
            result = await agent.process_visualization_request(test_message, mock_rag_sources)
            
            logger.info(f"📊 Result summary:")
            logger.info(f"   Success: {result.get('success', False)}")
            logger.info(f"   Error: {result.get('error', 'None')}")
            logger.info(f"   Generated images: {len(result.get('generated_images', []))}")
            logger.info(f"   Analysis type: {result.get('analysis', {}).get('visualization_type', 'unknown')}")
            
            if result.get('generated_images'):
                for i, img in enumerate(result['generated_images']):
                    logger.info(f"   Image {i+1}: {img.get('filename', 'unknown')} - {img.get('filepath', 'unknown')}")
            
        else:
            logger.warning("❌ Message not detected as visualization request")
            
    except Exception as e:
        logger.error(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_imagen_api())