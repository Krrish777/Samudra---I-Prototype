import asyncio
import json
import logging
import threading
import time
from pathlib import Path
from typing import Dict, Set, Optional
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent

from data_loader import load_and_chunk_csv, embed_texts
from vector_db import QdrantStorage

logger = logging.getLogger(__name__)

class CSVIngestTracker:
    """Tracks ingested CSV files to avoid duplicates"""
    
    def __init__(self, tracker_file: str = "ingestion_tracker.json"):
        self.tracker_file = Path(tracker_file)
        self.ingested_files: Dict[str, float] = self._load_tracker()
        
    def _load_tracker(self) -> Dict[str, float]:
        """Load ingestion tracker from file"""
        if self.tracker_file.exists():
            try:
                with open(self.tracker_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error loading ingestion tracker: {e}")
        return {}
    
    def _save_tracker(self):
        """Save ingestion tracker to file"""
        try:
            with open(self.tracker_file, 'w') as f:
                json.dump(self.ingested_files, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving ingestion tracker: {e}")
    
    def is_ingested(self, file_path: Path) -> bool:
        """Check if a file has been ingested"""
        file_key = str(file_path.absolute())
        if file_key not in self.ingested_files:
            return False
            
        # Check if file was modified after ingestion
        try:
            file_mtime = file_path.stat().st_mtime
            return self.ingested_files[file_key] >= file_mtime
        except Exception:
            return False
    
    def mark_ingested(self, file_path: Path):
        """Mark a file as ingested"""
        try:
            file_key = str(file_path.absolute())
            self.ingested_files[file_key] = file_path.stat().st_mtime
            self._save_tracker()
            logger.info(f"Marked {file_path.name} as ingested")
        except Exception as e:
            logger.error(f"Error marking file {file_path} as ingested: {e}")
    
    def get_status(self) -> Dict[str, int]:
        """Get ingestion status"""
        return {
            "total_ingested_files": len(self.ingested_files),
            "last_ingestion": max(self.ingested_files.values()) if self.ingested_files else 0
        }

class AutoCSVIngester:
    """Automated CSV ingestion system with file watching"""
    
    def __init__(self, 
                 data_folder: str = "data",
                 knowledge_base=None,
                 collection_name: str = "marine_data_knowledge"):
        self.data_folder = Path(data_folder)
        self.knowledge_base = knowledge_base
        self.collection_name = collection_name
        self.tracker = CSVIngestTracker()
        self.observer: Optional[Observer] = None
        self.ingestion_lock = threading.Lock()
        
    def ingest_csv_file(self, file_path: Path) -> bool:
        """Ingest a single CSV file"""
        with self.ingestion_lock:
            try:
                if self.tracker.is_ingested(file_path):
                    logger.debug(f"File {file_path.name} already ingested, skipping")
                    return True
                
                logger.info(f"Starting ingestion of {file_path.name}")
                
                # Load and chunk the CSV file
                chunks = load_and_chunk_csv(file_path)
                if not chunks:
                    logger.warning(f"No chunks generated from {file_path.name}")
                    return False
                
                # Generate embeddings
                embeddings = embed_texts(chunks)
                if not embeddings:
                    logger.error(f"Failed to generate embeddings for {file_path.name}")
                    return False
                
                # Store in traditional vector database
                import uuid
                ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_path.name}:{i}")) for i in range(len(chunks))]
                payloads = [{"source": file_path.name, "text": chunks[i]} for i in range(len(chunks))]
                
                db = QdrantStorage(collection=self.collection_name)
                db.upsert(ids, embeddings, payloads)
                
                # Also add to Agno knowledge base if available
                if self.knowledge_base:
                    # Create a temporary file with the content for Agno to process
                    import tempfile
                    import os
                    full_content = "\n\n".join(chunks)
                    
                    # Create temp file with the aggregated content
                    temp_file = tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8')
                    try:
                        temp_file.write(full_content)
                        temp_file.flush()
                        temp_file.close()
                        
                        # Add to Agno knowledge base using file path
                        self.knowledge_base.add_content(
                            path=temp_file.name,
                            name=file_path.name,
                            metadata={"collection": self.collection_name, "source": file_path.name, "file_path": str(file_path)}
                        )
                    finally:
                        # Clean up temp file
                        try:
                            os.unlink(temp_file.name)
                        except:
                            pass
                
                # Mark as ingested
                self.tracker.mark_ingested(file_path)
                
                logger.info(f"Successfully ingested {file_path.name} with {len(chunks)} chunks")
                return True
                
            except Exception as e:
                logger.error(f"Failed to ingest {file_path.name}: {str(e)}")
                return False
    
    def scan_and_ingest_existing_files(self):
        """Scan data folder and ingest all existing CSV files"""
        logger.info("Scanning for existing CSV files to ingest...")
        
        csv_files = []
        for pattern in ["**/*.csv"]:
            csv_files.extend(self.data_folder.glob(pattern))
        
        if not csv_files:
            logger.info("No CSV files found in data folder")
            return
        
        logger.info(f"Found {len(csv_files)} CSV files")
        
        # Check if we need to rebuild tracker from existing vector database
        if not self.tracker.ingested_files and self._has_existing_data():
            logger.info("Existing data found in vector database, rebuilding tracker...")
            self._rebuild_tracker_from_vector_db(csv_files)
        
        # Force re-ingestion if collection has insufficient data
        expected_minimum_points = len(csv_files) * 10
        current_points = 0
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient("http://localhost:6333")
            collection_info = client.get_collection(self.collection_name)
            current_points = collection_info.points_count
        except Exception:
            current_points = 0
            
        if current_points < expected_minimum_points:
            logger.info(f"Collection under-populated ({current_points} < {expected_minimum_points}), clearing tracker to force re-ingestion")
            self.tracker.ingested_files.clear()
            self.tracker._save_tracker()
        
        ingested_count = 0
        skipped_count = 0
        failed_count = 0
        
        for csv_file in csv_files:
            try:
                if self.tracker.is_ingested(csv_file):
                    skipped_count += 1
                    logger.debug(f"Skipping already ingested file: {csv_file.name}")
                    continue
                    
                if self.ingest_csv_file(csv_file):
                    ingested_count += 1
                else:
                    failed_count += 1
                    
            except Exception as e:
                logger.error(f"Error processing {csv_file.name}: {e}")
                failed_count += 1
        
        logger.info(f"Bulk ingestion completed - Ingested: {ingested_count}, Skipped: {skipped_count}, Failed: {failed_count}")
    
    def _has_existing_data(self) -> bool:
        """Check if vector database already has data"""
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient("http://localhost:6333")
            collection_info = client.get_collection(self.collection_name)
            return collection_info.points_count > 0
        except Exception:
            return False
    
    def _rebuild_tracker_from_vector_db(self, csv_files):
        """Rebuild tracker by checking if collection has sufficient data points"""
        logger.info("Rebuilding ingestion tracker from existing vector database data...")
        
        # Check if collection has sufficient data (should be thousands of points for 64 CSV files)
        expected_minimum_points = len(csv_files) * 10  # At least 10 points per CSV file
        current_points = 0
        
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient("http://localhost:6333")
            collection_info = client.get_collection(self.collection_name)
            current_points = collection_info.points_count
        except Exception as e:
            logger.warning(f"Could not get collection info: {e}")
            current_points = 0
        
        logger.info(f"Collection has {current_points} points, expected minimum: {expected_minimum_points}")
        
        if current_points < expected_minimum_points:
            logger.info("Insufficient data in collection - will re-ingest all files")
            # Don't mark files as ingested - let them be re-processed
            return
        
        # Only mark as ingested if we have sufficient data
        for csv_file in csv_files:
            try:
                # Mark file as ingested with current timestamp
                self.tracker.mark_ingested(csv_file)
                logger.debug(f"Marked {csv_file.name} as previously ingested")
            except Exception as e:
                logger.error(f"Error marking {csv_file.name} in tracker: {e}")
        logger.info(f"Tracker rebuilt for {len(csv_files)} files")
    
    def start_file_watcher(self):
        """Start watching for new CSV files"""
        if self.observer and self.observer.is_alive():
            logger.warning("File watcher already running")
            return
            
        class CSVFileHandler(FileSystemEventHandler):
            def __init__(self, ingester):
                self.ingester = ingester
                
            def on_created(self, event):
                if not event.is_directory and event.src_path.endswith('.csv'):
                    file_path = Path(event.src_path)
                    logger.info(f"New CSV file detected: {file_path.name}")
                    # Add small delay to ensure file is fully written
                    threading.Timer(2.0, lambda: self.ingester.ingest_csv_file(file_path)).start()
            
            def on_modified(self, event):
                if not event.is_directory and event.src_path.endswith('.csv'):
                    file_path = Path(event.src_path)
                    # Only process if file was significantly modified
                    if not self.ingester.tracker.is_ingested(file_path):
                        logger.info(f"Modified CSV file detected: {file_path.name}")
                        threading.Timer(2.0, lambda: self.ingester.ingest_csv_file(file_path)).start()
        
        self.observer = Observer()
        event_handler = CSVFileHandler(self)
        self.observer.schedule(event_handler, str(self.data_folder), recursive=True)
        self.observer.start()
        
        logger.info(f"Started file watcher for {self.data_folder}")
    
    def stop_file_watcher(self):
        """Stop the file watcher"""
        if self.observer and self.observer.is_alive():
            self.observer.stop()
            self.observer.join()
            logger.info("Stopped file watcher")
    
    def get_status(self) -> Dict:
        """Get ingestion status"""
        status = self.tracker.get_status()
        
        # Get vector database stats
        vector_db_points = 0
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient("http://localhost:6333")
            collection_info = client.get_collection(self.collection_name)
            vector_db_points = collection_info.points_count
        except Exception:
            pass
        
        status.update({
            "data_folder": str(self.data_folder),
            "collection_name": self.collection_name,
            "file_watcher_active": self.observer.is_alive() if self.observer else False,
            "vector_db_points": vector_db_points,
            "csv_files_in_folder": len(list(self.data_folder.glob("**/*.csv")))
        })
        return status
    
    def rebuild_tracker(self):
        """Manually rebuild the tracker from existing files and vector database"""
        csv_files = []
        for pattern in ["**/*.csv"]:
            csv_files.extend(self.data_folder.glob(pattern))
        
        if self._has_existing_data() and csv_files:
            logger.info(f"Manually rebuilding tracker for {len(csv_files)} CSV files...")
            self._rebuild_tracker_from_vector_db(csv_files)
            return True
        return False

# Global ingester instance
auto_ingester: Optional[AutoCSVIngester] = None

def initialize_auto_ingester(knowledge_base=None, collection_name: str = "marine_data_knowledge"):
    """Initialize the auto ingester"""
    global auto_ingester
    auto_ingester = AutoCSVIngester(
        knowledge_base=knowledge_base,
        collection_name=collection_name
    )
    return auto_ingester

def start_auto_ingestion(knowledge_base=None):
    """Start automated ingestion system"""
    global auto_ingester
    
    if not auto_ingester:
        auto_ingester = initialize_auto_ingester(knowledge_base)
    
    # Ingest existing files
    auto_ingester.scan_and_ingest_existing_files()
    
    # Start file watcher
    auto_ingester.start_file_watcher()
    
    return auto_ingester

def stop_auto_ingestion():
    """Stop automated ingestion system"""
    global auto_ingester
    if auto_ingester:
        auto_ingester.stop_file_watcher()

def get_ingestion_status() -> Dict:
    """Get current ingestion status"""
    global auto_ingester
    if auto_ingester:
        return auto_ingester.get_status()
    return {"error": "Auto ingester not initialized"}