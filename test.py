from agno.agent import Agent
from agno.models.huggingface import HuggingFace
from agno.os import AgentOS
from dotenv import load_dotenv
import logging
import os

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)



logger.info("Starting RAG API application initialization")
load_dotenv()

hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_API_KEY")
if hf_token:
    logger.info(f"HuggingFace token found in environment ({'HF_TOKEN' if os.getenv('HF_TOKEN') else 'HUGGING_FACE_API_KEY'})")
    # Set both environment variables to ensure compatibility
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HUGGING_FACE_API_KEY"] = hf_token
else:
    logger.warning("Neither HF_TOKEN nor HUGGING_FACE_API_KEY found in environment variables")

assistant =  Agent(
    model=HuggingFace(
        id="openai/gpt-oss-120b",  # Original powerful model 
        max_tokens=4096,
        temperature=0.7,
        api_key=hf_token,  # Explicitly pass the HuggingFace API key
    ))

agent_os = AgentOS(
    os_id="my-first-os",
    description="My first AgentOS",
    agents=[assistant],
)

app = agent_os.get_app()

if __name__ == "__main__":
    # Default port is 7777; change with port=...
    agent_os.serve(app="test:app", reload=True)