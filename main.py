import logging
import uuid
from pathlib import Path
from typing import List, Optional
import os
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from agno.agent import Agent, Message
from agno.models.huggingface import HuggingFace

from data_loader import load_and_chunk_csv, embed_texts
from vector_db import QdrantStorage
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.qdrant import Qdrant
from auto_ingester import start_auto_ingestion, stop_auto_ingestion, get_ingestion_status
from marine_agents import create_marine_research_agent, create_data_analysis_agent, create_technical_support_agent

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



logger.info("Starting RAG API application initialization")
load_dotenv()

# Verify HF token is available
hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY")
if hf_token:
    logger.info(f"HuggingFace token found in environment ({'HF_TOKEN' if os.getenv('HF_TOKEN') else 'HUGGING_FACE_API_KEY'})")
    # Set both environment variables to ensure compatibility
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HUGGING_FACE_API_KEY"] = hf_token
else:
    logger.warning("Neither HF_TOKEN nor HUGGING_FACE_API_KEY found in environment variables")

# Create FastAPI app with marine agents
app = FastAPI(
    title="Samudra Marine Data API with AI Agents",
    description="Retrieval-Augmented Generation API for marine data with AI agent collaboration",
    version="2.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5500", "http://127.0.0.1:5500", "*"],  # Allow frontend origins
    allow_credentials=True,
    allow_methods=["*"],  # Allow all methods including OPTIONS
    allow_headers=["*"],  # Allow all headers
)

# Mount static files for serving generated images
app.mount("/static", StaticFiles(directory="generated_charts"), name="static")

# Initialize vector database (legacy for search endpoint)
vector_db = QdrantStorage()

from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder

# Initialize embedder first to ensure consistency
embedder = SentenceTransformerEmbedder(
    id="sentence-transformers/all-MiniLM-L6-v2"  # Free, efficient model with 384 dimensions
)

# Initialize Qdrant with proper error handling for collection recreation
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams
    
    # Check if collection exists and recreate if dimensional mismatch
    qdrant_client = QdrantClient(url="http://localhost:6333")
    collection_name = "marine_data_knowledge"
    
    try:
        # Try to get collection info
        collection_info = qdrant_client.get_collection(collection_name)
        logger.info(f"Existing collection found: {collection_name}")
        
        # Check if dimensions match (384 for all-MiniLM-L6-v2)
        expected_dimensions = 384
        if hasattr(collection_info, 'config') and hasattr(collection_info.config, 'params'):
            current_dimensions = collection_info.config.params.vectors.size
            if current_dimensions != expected_dimensions:
                logger.warning(f"Dimension mismatch: expected {expected_dimensions}, found {current_dimensions}")
                logger.info("Recreating collection with correct dimensions...")
                qdrant_client.delete_collection(collection_name)
                qdrant_client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=expected_dimensions, distance=Distance.COSINE)
                )
                logger.info("Collection recreated successfully")
    except Exception as collection_error:
        logger.warning(f"Collection check failed: {str(collection_error)}")
        # Create collection if it doesn't exist
        try:
            qdrant_client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE)
            )
            logger.info("New collection created successfully")
        except Exception as create_error:
            logger.error(f"Failed to create collection: {str(create_error)}")

except Exception as qdrant_init_error:
    logger.error(f"Qdrant initialization error: {str(qdrant_init_error)}")

knowledge_base = Knowledge(
    vector_db=Qdrant(
        collection="marine_data_knowledge",
        url="http://localhost:6333",
        embedder=embedder
    )
)

import os
from typing import Optional

# Custom knowledge retriever function that uses our working vector_db.search()
def custom_knowledge_retriever(
    query: str,
    agent: Optional[Agent] = None,
    num_documents: Optional[int] = None,
    **kwargs
) -> Optional[list[dict]]:
    """
    Custom knowledge retriever that uses our working vector database search.
    This ensures the agent gets proper contexts, not just sources.
    """
    try:
        logger.info(f"Custom retriever searching for: '{query}'")
        
        # Handle None num_documents parameter
        if num_documents is None:
            num_documents = 5  # Default value
        
        logger.info(f"Using num_documents: {num_documents}")
        
        # Use our working embedder and vector_db
        query_embedding = embedder.get_embedding(query)
        if not query_embedding:
            logger.warning("Failed to generate query embedding")
            return None
            
        # Use our working vector search with proper parameter
        search_results = vector_db.search(query_embedding, top_k=num_documents)
        
        if not search_results or not search_results.get('contexts'):
            logger.warning("No contexts found in vector search")
            return None
            
        contexts = search_results.get('contexts', [])
        sources = search_results.get('sources', [])
        
        logger.info(f"Custom retriever found {len(contexts)} contexts from {len(sources)} sources")
        
        # Format results for the agent (proper Document structure)
        documents = []
        for i, context in enumerate(contexts):
            source_name = sources[i] if i < len(sources) else f"Unknown_{i}"
            doc = {
                "id": f"doc_{i}_{hash(context[:100]) % 10000}",  # Generate unique ID
                "name": source_name,  # Document name (source file)
                "content": context,   # The actual text content
                "meta_data": {
                    "source": source_name,
                    "index": i,
                    "type": "marine_data"
                },
                "size": len(context)  # Content size
            }
            documents.append(doc)
            
        logger.info(f"Formatted {len(documents)} documents for agent")
        return documents
        
    except Exception as e:
        logger.error(f"Custom knowledge retriever failed: {str(e)}")
        return None

rag_agent = Agent(
    model=HuggingFace(
        id="openai/gpt-oss-20b",  # Original powerful model 
        max_tokens=4096,
        temperature=0.7,
        api_key=hf_token,  # Explicitly pass the HuggingFace API key
    ),
    name="Marine Data Assistant",
    role="Expert marine data analyst and research assistant",
    knowledge_retriever=custom_knowledge_retriever,  # Use our custom retriever
    search_knowledge=True,  # Enable knowledge search
    instructions=[
        "You are an expert marine data analyst with access to extensive oceanographic datasets.",
        "Always search your knowledge base before answering questions about marine data.",
        "Provide accurate, evidence-based responses with proper source citations.",
        "When discussing marine data, include relevant context about measurement conditions, locations, and time periods.",
        "Use the provided context from the knowledge base to give detailed, specific answers.",
        "Be conversational and helpful while maintaining scientific accuracy.",
        "If there are any technical issues with the knowledge base, provide helpful marine science information based on your training.",
    ],
    markdown=True,
)

# Pydantic models for API
class SearchQuery(BaseModel):
    query: str
    top_k: int = 5

class SearchResponse(BaseModel):
    contexts: List[str]
    sources: List[str]
    query: str

class IngestionRequest(BaseModel):
    file_path: str
    collection_name: Optional[str] = "marine_data_knowledge"

class IngestionResponse(BaseModel):
    status: str
    message: str
    chunks_processed: int

class ChatMessage(BaseModel):
    role: str  # 'user' or 'assistant'
    content: str

class ChatRequest(BaseModel):
    message: str
    history: List[ChatMessage] = []
    use_knowledge: bool = True

class ChatResponse(BaseModel):
    response: str
    sources: List[str] = []
    contexts: List[str] = []  # Add contexts for debugging
    conversation_id: Optional[str] = None



# API Endpoints
@app.get("/")
async def root():
    """Root endpoint - API status."""
    return {
        "message": "Samudra Marine Data API with AI Agents is running",
        "version": "2.0.0",
        "features": ["RAG", "AI Agents", "Auto-Ingestion", "Marine Data Analysis"],
        "agents": ["Marine Research Agent", "Data Analysis Agent", "Technical Support Agent"],
        "status": "healthy"
    }

@app.get("/api/status")
async def api_status():
    """API status endpoint."""
    return {
        "message": "Samudra Marine Data API with AI Agents is running",
        "version": "2.0.0",
        "features": ["RAG", "AI Agents", "Auto-Ingestion", "Marine Data Analysis"],
        "agents": ["Marine Research Agent", "Data Analysis Agent", "Technical Support Agent"],
        "status": "healthy"
    }

@app.post("/search", response_model=SearchResponse)
async def search_content(query: SearchQuery):
    """Search for similar content in the vector database."""
    try:
        # Use the same embedder as the knowledge base for consistency
        query_embedding = embedder.get_embedding(query.query)
        if not query_embedding:
            raise HTTPException(status_code=500, detail="Failed to generate query embedding")
        
        logger.info(f"Searching for: '{query.query}' with embedding dimension: {len(query_embedding)}")
        
        # Search in vector database using consistent collection
        results = vector_db.search(query_embedding, top_k=query.top_k)
        
        logger.info(f"Found {len(results['contexts'])} relevant chunks")
        
        return SearchResponse(
            contexts=results["contexts"],
            sources=results["sources"],
            query=query.query
        )
    except Exception as e:
        logger.error(f"Search failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")

@app.post("/ingest", response_model=IngestionResponse)
async def ingest_csv(request: IngestionRequest, background_tasks: BackgroundTasks):
    """Ingest a CSV file into the vector database."""
    try:
        file_path = Path(request.file_path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {request.file_path}")
        
        # Process CSV ingestion directly using background task
        def process_csv_ingestion():
            try:
                logger.info(f"Processing CSV ingestion for file: {file_path}")
                
                # Load and chunk the CSV file
                chunks = load_and_chunk_csv(file_path)
                if not chunks:
                    logger.error("No chunks generated from CSV file")
                    return
                
                # Generate embeddings using consistent embedder
                embeddings = [embedder.get_embedding(chunk) for chunk in chunks]
                embeddings = [emb for emb in embeddings if emb is not None]  # Filter None values
                
                if not embeddings:
                    logger.error("Failed to generate embeddings")
                    return
                
                if len(embeddings) != len(chunks):
                    logger.warning(f"Embedding count mismatch: {len(embeddings)} embeddings for {len(chunks)} chunks")
                    # Adjust chunks to match embeddings
                    chunks = chunks[:len(embeddings)]
                
                logger.info(f"Generated {len(embeddings)} embeddings with dimension {len(embeddings[0]) if embeddings else 0}")
                
                # Store in traditional vector database for search endpoint
                ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_path.name}:{i}")) for i in range(len(chunks))]
                payloads = [{"source": file_path.name, "text": chunks[i], "file_path": str(file_path)} for i in range(len(chunks))]
                
                # Use the same collection as knowledge base
                db = QdrantStorage(collection="marine_data_knowledge")
                db.upsert(ids, embeddings, payloads)
                
                # Also add to Agno knowledge base for conversational RAG
                # Convert chunks to text content and add to knowledge base
                full_content = "\n\n".join(chunks)
                knowledge_base.add_content(
                    content=full_content,
                    name=file_path.name,
                    metadata={"collection": request.collection_name, "source": file_path.name}
                )
                
                logger.info(f"CSV ingestion completed successfully for {file_path.name}. Processed {len(chunks)} chunks.")
                
            except Exception as e:
                logger.error(f"Background CSV ingestion failed: {str(e)}")
        
        # Add background task
        background_tasks.add_task(process_csv_ingestion)
        
        return IngestionResponse(
            status="processing",
            message=f"CSV ingestion started for {file_path.name}",
            chunks_processed=0
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Ingestion failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/chat", response_model=ChatResponse)
async def chat_with_agent(request: ChatRequest):
    """Chat with the conversational RAG agent."""
    try:
        # Prepare conversation history
        messages = []
        for msg in request.history:
            messages.append(Message(role=msg.role, content=msg.content))
        
        # Add current user message
        messages.append(Message(role="user", content=request.message))
        
        # Get response from agent (now with proper context from custom retriever)
        response = rag_agent.run(messages)
        
        # Extract sources from the custom retriever's recent search
        sources = []
        contexts = []
        
        if request.use_knowledge:
            try:
                # Get fresh search results for source tracking
                query_embedding = embedder.get_embedding(request.message)
                if query_embedding:
                    search_results = vector_db.search(query_embedding, top_k=3)
                    if search_results:
                        sources = search_results.get('sources', [])
                        contexts = search_results.get('contexts', [])
                        logger.info(f"Found {len(contexts)} contexts and {len(sources)} sources")
                    else:
                        logger.warning("No search results found")
                else:
                    logger.warning("Failed to generate query embedding")
                    
            except Exception as e:
                logger.warning(f"Could not retrieve sources: {str(e)}")
                sources = ["Marine Data Repository"]  # Fallback source
        
        return ChatResponse(
            response=response.content if hasattr(response, 'content') else str(response),
            sources=list(set(sources)),  # Remove duplicates
            contexts=contexts,  # Include contexts for debugging
            conversation_id=str(uuid.uuid4())
        )
        
    except Exception as e:
        logger.error(f"Chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")

@app.get("/collections")
async def list_collections():
    """List available collections in the vector database."""
    try:
        collections = vector_db.client.get_collections()
        collection_names = []
        
        if hasattr(collections, 'collections'):
            for col in collections.collections:
                if hasattr(col, 'name'):
                    collection_names.append(col.name)
                else:
                    # Fallback: try to get name from string representation
                    collection_names.append(str(col))
        
        return {"collections": collection_names}
    except Exception as e:
        logger.error(f"Failed to list collections: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to list collections: {str(e)}")

@app.get("/knowledge/info")
async def get_knowledge_info():
    """Get information about the knowledge base."""
    try:
        # Get info from the Qdrant vector database
        info = {
            "vector_db_type": "Qdrant",
            "collection": "marine_data_knowledge",
            "status": "active"
        }
        return info
    except Exception as e:
        logger.error(f"Failed to get knowledge info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get knowledge info: {str(e)}")

@app.get("/ingestion/status")
async def ingestion_status():
    """Get the status of automated CSV ingestion."""
    try:
        status = get_ingestion_status()
        return status
    except Exception as e:
        logger.error(f"Failed to get ingestion status: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get ingestion status: {str(e)}")

@app.post("/ingestion/rebuild-tracker")
async def rebuild_ingestion_tracker():
    """Manually rebuild the ingestion tracker from existing vector database data."""
    try:
        from auto_ingester import auto_ingester
        if auto_ingester and auto_ingester.rebuild_tracker():
            return {"status": "success", "message": "Ingestion tracker rebuilt successfully"}
        else:
            return {"status": "no_action", "message": "No existing data found or no CSV files to track"}
    except Exception as e:
        logger.error(f"Failed to rebuild tracker: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to rebuild tracker: {str(e)}")

# Initialize marine agents for direct use
logger.info("Initializing marine AI agents...")
try:
    marine_research_agent = create_marine_research_agent()
    data_analysis_agent = create_data_analysis_agent()
    technical_support_agent = create_technical_support_agent()
    logger.info("✅ Marine AI agents initialized successfully")
    logger.info("🔬 Marine Research Agent ready")
    logger.info("📊 Data Analysis Agent ready")
    logger.info("� Technical Support Agent ready")
except Exception as e:
    logger.error(f"❌ Failed to initialize marine agents: {e}")
    marine_research_agent = None
    data_analysis_agent = None
    technical_support_agent = None

logger.info("Samudra Marine Data API with AI Agents initialization completed")

# Direct Agent Chat Endpoints
@app.post("/agents/research/chat")
async def chat_with_research_agent(request: ChatRequest):
    """Chat directly with the Marine Research Agent."""
    try:
        if not marine_research_agent:
            raise HTTPException(status_code=503, detail="Marine Research Agent not available")
        
        # Prepare conversation history
        messages = []
        for msg in request.history:
            messages.append(Message(role=msg.role, content=msg.content))
        
        # Add current user message
        messages.append(Message(role="user", content=request.message))
        
        # Get response from research agent
        response = marine_research_agent.run(messages)
        
        return ChatResponse(
            response=response.content if hasattr(response, 'content') else str(response),
            sources=[],
            conversation_id=str(uuid.uuid4())
        )
        
    except Exception as e:
        logger.error(f"Marine Research Agent chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Marine Research Agent chat failed: {str(e)}")

@app.post("/agents/analysis/chat")
async def chat_with_analysis_agent(request: ChatRequest):
    """Chat directly with the Data Analysis Agent."""
    try:
        if not data_analysis_agent:
            raise HTTPException(status_code=503, detail="Data Analysis Agent not available")
        
        # Prepare conversation history
        messages = []
        for msg in request.history:
            messages.append(Message(role=msg.role, content=msg.content))
        
        # Add current user message
        messages.append(Message(role="user", content=request.message))
        
        # Get response from analysis agent
        response = data_analysis_agent.run(messages)
        
        return ChatResponse(
            response=response.content if hasattr(response, 'content') else str(response),
            sources=[],
            conversation_id=str(uuid.uuid4())
        )
        
    except Exception as e:
        logger.error(f"Data Analysis Agent chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Data Analysis Agent chat failed: {str(e)}")

@app.post("/agents/support/chat")
async def chat_with_support_agent(request: ChatRequest):
    """Chat directly with the Technical Support Agent."""
    try:
        if not technical_support_agent:
            raise HTTPException(status_code=503, detail="Technical Support Agent not available")
        
        # Prepare conversation history
        messages = []
        for msg in request.history:
            messages.append(Message(role=msg.role, content=msg.content))
        
        # Add current user message
        messages.append(Message(role="user", content=request.message))
        
        # Get response from support agent
        response = technical_support_agent.run(messages)
        
        return ChatResponse(
            response=response.content if hasattr(response, 'content') else str(response),
            sources=[],
            conversation_id=str(uuid.uuid4())
        )
        
    except Exception as e:
        logger.error(f"Technical Support Agent chat failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Technical Support Agent chat failed: {str(e)}")

@app.get("/agents/status")
async def get_agents_status():
    """Get the status of all marine agents."""
    return {
        "marine_research_agent": {
            "name": "Marine Research Agent",
            "status": "active" if marine_research_agent else "inactive",
            "description": "Expert in oceanographic research and marine data analysis"
        },
        "data_analysis_agent": {
            "name": "Data Analysis Agent", 
            "status": "active" if data_analysis_agent else "inactive",
            "description": "Expert in marine data statistical analysis and pattern recognition"
        },
        "technical_support_agent": {
            "name": "Technical Support Agent",
            "status": "active" if technical_support_agent else "inactive", 
            "description": "Expert in system operations, data ingestion, and technical troubleshooting"
        }
    }

# Startup event to initialize auto ingestion
@app.on_event("startup")
async def startup_event():
    """Initialize automated CSV ingestion on startup"""
    logger.info("Starting automated CSV ingestion system...")
    try:
        # Initialize auto ingester with the correct collection name that matches knowledge base
        from auto_ingester import initialize_auto_ingester
        auto_ingester = initialize_auto_ingester(
            knowledge_base=knowledge_base, 
            collection_name="marine_data_knowledge"  # Match the knowledge base collection
        )
        # Force re-scan to populate the new collection
        auto_ingester.scan_and_ingest_existing_files()
        auto_ingester.start_file_watcher()
        logger.info("Automated CSV ingestion system started successfully")
    except Exception as e:
        logger.error(f"Failed to start auto ingestion: {e}")

# Shutdown event to clean up auto ingestion
@app.on_event("shutdown")
async def shutdown_event():
    """Clean up automated CSV ingestion on shutdown"""
    logger.info("Stopping automated CSV ingestion system...")
    try:
        stop_auto_ingestion()
        logger.info("Automated CSV ingestion system stopped")
    except Exception as e:
        logger.error(f"Error stopping auto ingestion: {e}")

if __name__ == "__main__":
    logger.info("Starting Samudra Marine Data API server with AI Agents...")
    logger.info("Visit http://localhost:7777 for the main API")
    logger.info("Visit http://localhost:7777/docs for API documentation")
    logger.info("Visit http://localhost:7777/api/status for system status")
    
    # Use uvicorn to serve the FastAPI app
    import uvicorn
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=7777,
        reload=True,  # Enable reload for development
        log_level="info"
    )