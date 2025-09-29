#!/usr/bin/env python3
"""Manually run data ingestion."""

import logging
from pathlib import Path
from auto_ingester import AutoCSVIngester

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def manual_ingestion():
    """Manually run CSV ingestion."""
    
    try:
        logger.info("Starting manual CSV ingestion...")
        
        # Initialize ingester
        ingester = AutoCSVIngester(
            data_folder="data",
            collection_name="marine_data_knowledge"
        )
        
        # Run bulk ingestion
        logger.info("Running bulk ingestion...")
        result = ingester.scan_and_ingest_existing_files()
        
        logger.info(f"Ingestion completed!")
        logger.info(f"Result: {result}")
        
    except Exception as e:
        logger.error(f"Manual ingestion failed: {e}")
        raise

if __name__ == "__main__":
    manual_ingestion()