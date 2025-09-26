"""
Marine Data Multi-Agent System using AgentOS
Integrates with existing Qdrant vector database and marine data ingestion system
"""

import os
import logging
from pathlib import Path
from typing import List, Optional

from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.huggingface import HuggingFace
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.qdrant import Qdrant
from agno.knowledge.embedder.sentence_transformer import SentenceTransformerEmbedder

from dotenv import load_dotenv

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Verify HF token
hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY")
if not hf_token:
    raise ValueError("HuggingFace API token not found. Please set HF_TOKEN or HUGGING_FACE_API_KEY environment variable.")

# Set optional security key for control plane access (if desired)
os_security_key = os.getenv("OS_SECURITY_KEY")
if os_security_key:
    logger.info("AgentOS security key configured for control plane authentication")
else:
    logger.info("AgentOS running without security key (open access mode)")

# Set up agent storage (SQLite for sessions/memories)
agent_storage_path = "agent_storage/marine_agents.db"

# Ensure agent storage directory exists
os.makedirs("agent_storage", exist_ok=True)

# Create SQLite database for agent memories and sessions with proper initialization
agent_db = SqliteDb(
    db_file=agent_storage_path,
    session_table="agent_sessions"
)

# Initialize database tables
try:
    agent_db.create()
    logger.info(f"Agent database initialized: {agent_storage_path}")
except Exception as e:
    logger.warning(f"Database already exists or creation skipped: {e}")

# Set up Knowledge base using existing Qdrant instance
knowledge_base = Knowledge(
    name="Marine Data Knowledge",
    vector_db=Qdrant(
        collection="marine_data_knowledge",
        url="http://localhost:6333",
        embedder=SentenceTransformerEmbedder(
            id="sentence-transformers/all-MiniLM-L6-v2"
        )
    )
)

# Create specialized marine data agents
def create_marine_research_agent() -> Agent:
    """Marine Research Agent - Specializes in oceanographic research and data interpretation"""
    return Agent(
        id="marine-research-agent",
        name="Marine Research Agent",
        role="Expert in oceanographic research and marine data analysis",
        model=HuggingFace(
            id="openai/gpt-oss-120b",
            max_tokens=4096,
            temperature=0.7,
            api_key=hf_token,
        ),
        tools=[DuckDuckGoTools()],
        knowledge=knowledge_base,
        db=agent_db,
        instructions=[
            "You are an expert marine researcher with deep knowledge of oceanographic data.",
            "Always search your knowledge base for relevant marine data before answering.",
            "Focus on Argo float data, temperature/salinity profiles, and ocean dynamics.",
            "Provide scientific context and references when discussing marine phenomena.",
            "Explain complex oceanographic concepts in an accessible manner.",
            "When discussing data trends, always mention measurement uncertainties and limitations.",
        ],
        add_history_to_context=True,
        num_history_runs=5,
        add_datetime_to_context=True,
        enable_user_memories=True,
        markdown=True,
    )

def create_data_analysis_agent() -> Agent:
    """Data Analysis Agent - Specializes in statistical analysis and visualization"""
    return Agent(
        id="data-analysis-agent",
        name="Data Analysis Agent",
        role="Expert in marine data statistical analysis and pattern recognition",
        model=HuggingFace(
            id="openai/gpt-oss-120b",
            max_tokens=4096,
            temperature=0.5,  # Lower temperature for more precise analysis
            api_key=hf_token,
        ),
        knowledge=knowledge_base,
        db=agent_db,
        instructions=[
            "You are a data analysis expert specializing in oceanographic datasets.",
            "Focus on statistical analysis, trend identification, and data quality assessment.",
            "Always search the knowledge base for relevant data before performing analysis.",
            "Provide quantitative insights with proper statistical context.",
            "Suggest appropriate visualization methods for marine data.",
            "Identify data gaps, anomalies, and quality control issues.",
            "Use tables and structured formats when presenting analytical results.",
        ],
        add_history_to_context=True,
        num_history_runs=3,
        add_datetime_to_context=True,
        enable_user_memories=True,
        markdown=True,
    )

def create_technical_support_agent() -> Agent:
    """Technical Support Agent - Helps with system operations and data management"""
    return Agent(
        id="technical-support-agent",
        name="Technical Support Agent",
        role="Expert in system operations, data ingestion, and technical troubleshooting",
        model=HuggingFace(
            id="openai/gpt-oss-120b",
            max_tokens=3072,
            temperature=0.3,  # Very precise for technical issues
            api_key=hf_token,
        ),
        knowledge=knowledge_base,
        db=agent_db,
        instructions=[
            "You are a technical expert for marine data systems and operations.",
            "Help users with data ingestion, vector database queries, and system status.",
            "Provide clear guidance on CSV file formats, data quality, and troubleshooting.",
            "Monitor system performance and suggest optimizations.",
            "Explain technical concepts related to Qdrant, embeddings, and data processing.",
            "Always check system status before providing technical advice.",
        ],
        add_history_to_context=True,
        num_history_runs=3,
        add_datetime_to_context=True,
        enable_user_memories=True,
        markdown=True,
    )

if __name__ == "__main__":
    """Test the individual marine agents"""
    
    # Create and test individual agents
    print("\n" + "="*60)
    print("TESTING MARINE AI AGENTS")
    print("="*60)
    
    test_question = "What can you tell me about the temperature profiles in our marine dataset?"
    
    try:
        # Test Marine Research Agent
        research_agent = create_marine_research_agent()
        print(f"\n🔬 Marine Research Agent:")
        response = research_agent.run(test_question)
        print(f"Response: {response.content if hasattr(response, 'content') else str(response)[:200]}...")
        
        # Test Data Analysis Agent
        analysis_agent = create_data_analysis_agent()
        print(f"\n📊 Data Analysis Agent:")
        response = analysis_agent.run("Analyze the statistical patterns in marine temperature data")
        print(f"Response: {response.content if hasattr(response, 'content') else str(response)[:200]}...")
        
        # Test Technical Support Agent
        support_agent = create_technical_support_agent()
        print(f"\n🔧 Technical Support Agent:")
        response = support_agent.run("How do I check the status of the marine data ingestion system?")
        print(f"Response: {response.content if hasattr(response, 'content') else str(response)[:200]}...")
        
    except Exception as e:
        print(f"Error testing agents: {e}")
        logger.error(f"Agent test failed: {e}")