#!/usr/bin/env python3
"""
Complete CSV Data Ingestion Pipeline for Samudra Project
Handles loading, chunking, embedding, and storing CSV data in Qdrant vector database.
"""

import os
import uuid
from pathlib import Path
from typing import List, Optional
import pandas as pd

from data_loader import load_and_chunk_csv, embed_texts
from vector_db import QdrantStorage


class CSVIngestionPipeline:
    def __init__(self, qdrant_url: str = "http://localhost:6333", collection_name: str = "marine_data_knowledge"):
        """Initialize the CSV ingestion pipeline."""
        self.vector_db = QdrantStorage(url=qdrant_url, collection=collection_name)
        self.processed_files = set()
        
    def process_single_csv(self, csv_path: Path, batch_size: int = 50) -> bool:
        """Process a single CSV file and store it in the vector database."""
        try:
            print(f"\n📄 Processing: {csv_path.name}")
            
            # Load and chunk the CSV
            chunks = load_and_chunk_csv(csv_path)
            if not chunks:
                print(f"⚠️  No chunks generated from {csv_path.name}")
                return False
                
            print(f"📝 Generated {len(chunks)} chunks")
            
            # Process in batches to avoid memory issues
            total_processed = 0
            for i in range(0, len(chunks), batch_size):
                batch_chunks = chunks[i:i + batch_size]
                
                # Generate embeddings
                embeddings = embed_texts(batch_chunks)
                if not embeddings:
                    print(f"❌ Failed to generate embeddings for batch {i//batch_size + 1}")
                    continue
                
                # Create unique IDs and payloads
                ids = [str(uuid.uuid4()) for _ in batch_chunks]
                payloads = [
                    {
                        "text": chunk,
                        "source": csv_path.name,
                        "chunk_index": i + j,
                        "file_path": str(csv_path)
                    }
                    for j, chunk in enumerate(batch_chunks)
                ]
                
                # Store in vector database
                try:
                    self.vector_db.upsert(ids, embeddings, payloads)
                    total_processed += len(batch_chunks)
                    print(f"✅ Stored batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")
                except Exception as e:
                    print(f"❌ Error storing batch: {e}")
                    return False
            
            print(f"🎉 Successfully processed {csv_path.name}: {total_processed} chunks stored")
            self.processed_files.add(str(csv_path))
            return True
            
        except Exception as e:
            print(f"❌ Error processing {csv_path.name}: {e}")
            return False
    
    def process_directory(self, data_dir: Path, pattern: str = "*.csv") -> dict:
        """Process all CSV files in a directory."""
        results = {"success": [], "failed": []}
        
        csv_files = list(data_dir.glob(pattern))
        if not csv_files:
            print(f"⚠️  No CSV files found in {data_dir} with pattern {pattern}")
            return results
        
        print(f"🗂️  Found {len(csv_files)} CSV files to process")
        
        for csv_file in csv_files:
            if self.process_single_csv(csv_file):
                results["success"].append(str(csv_file))
            else:
                results["failed"].append(str(csv_file))
        
        return results
    
    def search_similar(self, query: str, top_k: int = 5) -> dict:
        """Search for similar content using a text query."""
        try:
            # Generate embedding for the query
            query_embedding = embed_texts([query])
            if not query_embedding:
                return {"error": "Failed to generate query embedding"}
            
            # Search in vector database
            results = self.vector_db.search(query_embedding[0], top_k=top_k)
            return results
            
        except Exception as e:
            return {"error": f"Search failed: {e}"}


def main():
    """Main function to demonstrate the ingestion pipeline."""
    print("🌊 Samudra CSV Ingestion Pipeline")
    print("=" * 50)
    
    # Initialize pipeline
    pipeline = CSVIngestionPipeline()
    
    # Define data directories
    base_dir = Path("data")
    data_dirs = [
        base_dir / "Meta Data",
        base_dir / "Misc Data", 
        base_dir / "Tech Data"
    ]
    
    # Process each directory
    all_results = {"success": [], "failed": []}
    
    for data_dir in data_dirs:
        if data_dir.exists():
            print(f"\n🗂️  Processing directory: {data_dir}")
            results = pipeline.process_directory(data_dir)
            all_results["success"].extend(results["success"])
            all_results["failed"].extend(results["failed"])
        else:
            print(f"⚠️  Directory not found: {data_dir}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("📊 INGESTION SUMMARY")
    print("=" * 50)
    print(f"✅ Successfully processed: {len(all_results['success'])} files")
    print(f"❌ Failed to process: {len(all_results['failed'])} files")
    
    if all_results["failed"]:
        print("\nFailed files:")
        for failed_file in all_results["failed"]:
            print(f"  - {failed_file}")
    
    # Example search
    if all_results["success"]:
        print("\n🔍 Testing search functionality...")
        search_results = pipeline.search_similar("temperature salinity depth", top_k=3)
        print(f"Found {len(search_results.get('contexts', []))} similar chunks")


if __name__ == "__main__":
    main()