import logging
import time
from pathlib import Path
from typing import List

from sentence_transformers import SentenceTransformer
from llama_index.readers.file import CSVReader
from llama_index.core.node_parser import SentenceSplitter

logger = logging.getLogger(__name__)

# Initialize model
logger.info("Loading SentenceTransformer model")
model = SentenceTransformer('all-MiniLM-L6-v2')
logger.info(f"Model loaded, embedding dimension: {model.get_sentence_embedding_dimension()}")

# Initialize splitter
splitter = SentenceSplitter(chunk_size=512, chunk_overlap=50)

def load_and_chunk_csv(file_path: Path) -> List[str]:
    """Load CSV file and chunk it into smaller pieces for embedding."""
    logger.info(f"Loading and chunking CSV file: {file_path}")
    
    try:
        # Check file exists
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Load documents
        reader = CSVReader()
        documents = reader.load_data(file=file_path)
        logger.info(f"Loaded {len(documents)} documents from CSV")
        
        # Split into chunks
        nodes = splitter.get_nodes_from_documents(documents)
        chunks = [node.text for node in nodes]
        
        logger.info(f"Created {len(chunks)} chunks")
        return chunks
        
    except Exception as e:
        logger.error(f"Error loading CSV file {file_path}: {str(e)}")
        return []

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Convert text chunks into embeddings using SentenceTransformer."""
    logger.info(f"Generating embeddings for {len(texts)} texts")
    
    if not texts:
        logger.warning("No texts provided for embedding")
        return []
    
    try:
        # Generate embeddings
        embeddings = model.encode(texts, show_progress_bar=True, batch_size=32)
        embeddings_list = embeddings.tolist()
        
        logger.info(f"Generated {len(embeddings_list)} embeddings with dimension {len(embeddings_list[0])}")
        return embeddings_list
        
    except Exception as e:
        logger.error(f"Error generating embeddings: {str(e)}")
        return []