import logging
import uuid
from pathlib import Path
from typing import List, Optional
import os
from fastapi import FastAPI, HTTPException, BackgroundTasks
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

# Initialize vector database (legacy for search endpoint)
vector_db = QdrantStorage()

from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder

knowledge_base = Knowledge(
    vector_db=Qdrant(
        collection="marine_data_knowledge",
        url="http://localhost:6333",
        embedder=SentenceTransformerEmbedder(
            id="sentence-transformers/all-MiniLM-L6-v2"  # Free, efficient model with 384 dimensions
        )
    )
)

import os
rag_agent = Agent(
    model=HuggingFace(
        id="openai/gpt-oss-120b",  # Original powerful model 
        max_tokens=4096,
        temperature=0.7,
        api_key=hf_token,  # Explicitly pass the HuggingFace API key
    ),
    name="Marine Data Assistant",
    role="Expert marine data analyst and research assistant",
    knowledge=knowledge_base,
    search_knowledge=True,
    instructions=[
        "You are an expert marine data analyst with access to extensive oceanographic datasets.",
        "Always search your knowledge base before answering questions about marine data.",
        "Provide accurate, evidence-based responses with proper source citations.",
        "When discussing marine data, include relevant context about measurement conditions, locations, and time periods.",
        "If you don't find relevant information in the knowledge base, clearly state this and provide general guidance.",
        "Be conversational and helpful while maintaining scientific accuracy.",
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
    collection_name: Optional[str] = "AGRO dataset"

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
        # Generate embedding for the query
        query_embeddings = embed_texts([query.query])
        if not query_embeddings:
            raise HTTPException(status_code=500, detail="Failed to generate query embedding")
        
        # Search in vector database
        results = vector_db.search(query_embeddings[0], top_k=query.top_k)
        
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
                
                # Generate embeddings
                embeddings = embed_texts(chunks)
                if not embeddings:
                    logger.error("Failed to generate embeddings")
                    return
                
                # Store in traditional vector database for search endpoint
                ids = [str(uuid.uuid5(uuid.NAMESPACE_URL, f"{file_path.name}:{i}")) for i in range(len(chunks))]
                payloads = [{"source": file_path.name, "text": chunks[i]} for i in range(len(chunks))]
                
                db = QdrantStorage(collection=request.collection_name)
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
        
        # Get response from agent
        response = rag_agent.run(messages)
        
        # Extract sources from the agent's knowledge search if available
        sources = []
        if request.use_knowledge:
            # Try to search knowledge base for relevant sources
            try:
                search_results = knowledge_base.search(request.message, num_documents=3)
                sources = [doc.name or "Unknown" for doc in search_results if hasattr(doc, 'name')]
            except Exception as e:
                logger.warning(f"Could not retrieve sources: {str(e)}")
        
        return ChatResponse(
            response=response.content if hasattr(response, 'content') else str(response),
            sources=list(set(sources)),  # Remove duplicates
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
        return {"collections": [col.name for col in collections.collections]}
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
        start_auto_ingestion(knowledge_base=knowledge_base)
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