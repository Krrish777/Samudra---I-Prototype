
Your task is to implement team of ai agents, implementing context engineering, include dependencies, agent states, initialize memory both long term memory for the whole project and short term for memory for each sessions, multimodel agents, implement custom loggers, team sessions, context engineering, delegate tasks to members, resoning, human in the loop agents, evals 

You are tasked with implementing a world-class **team of AI agents** for the Samudra Marine Data Analysis System. This is a sophisticated oceanographic research platform that processes Argo float data and marine datasets. You must create a **production-ready, enterprise-grade multi-agent system** with advanced capabilities.

### **🎯 Core Requirements - Implement ALL Features**

#### **1. Team Architecture & Agent Types**

- **Marine Research Agent**: Oceanographic research specialist with deep domain knowledge
- **Data Analysis Agent**: Statistical analysis and pattern recognition expert
- **Technical Support Agent**: System operations and data management expert
- **Quality Control Agent**: Data validation and integrity specialist
- **Coordinator Agent**: Team orchestration and task delegation leader
- **Multimodal Agent**: Handles images, charts, and visual marine data analysis

#### **2. Advanced Context Engineering**

- **Dynamic Context Windows**: Implement sliding window context management (8K-32K tokens)
- **Hierarchical Context**: Multi-layer context with immediate, session, and project levels
- **Context Compression**: Intelligent summarization of long conversations
- **Contextual Embeddings**: Vector-based context retrieval for relevant information
- **Cross-Agent Context Sharing**: Shared context pool for collaborative reasoning

#### **3. Memory Systems Implementation**
# Long-term Memory (Project-wide)
- Knowledge Graph: Entity-relationship mapping of marine data concepts
- Vector Database: Persistent embeddings of research findings and patterns
- Historical Analysis: Time-series analysis of previous research outcomes
- Domain Expertise: Accumulated scientific knowledge base

# Short-term Memory (Session-specific)  
- Conversation History: Multi-turn dialogue tracking
- Active Tasks: Current work items and progress state
- Temporary Insights: Session-based discoveries and hypotheses
- User Preferences: Personalized interaction patterns

#### **4. Dependencies & Infrastructure**

- **Core Framework**: Agno 2.0.10+ with AgentOS integration
- **Vector Storage**: Qdrant with marine_data_knowledge collection
- **Model Provider**: HuggingFace (openai/gpt-oss-120b)
- **Database**: SQLite for agent sessions/memories
- **API Framework**: FastAPI with async operations
- **Real-time Communication**: WebSocket support for agent collaboration
- **Monitoring**: Custom loggers with structured logging

#### **5. Agent States & Lifecycle Management**
class AgentState(Enum):
    INITIALIZING = "initializing"
    IDLE = "idle" 
    PROCESSING = "processing"
    COLLABORATING = "collaborating"
    LEARNING = "learning"
    ERROR = "error"
    MAINTENANCE = "maintenance"

State transitions with proper error handling
Graceful degradation and recovery mechanisms
Health checks and self-healing capabilities

#### **6. Custom Logger Implementation**

- **Structured Logging**: JSON-formatted logs with agent_id, task_id, timestamp
- **Performance Metrics**: Response times, token usage, accuracy scores
- **Error Tracking**: Detailed error traces with context preservation
- **Audit Trails**: Complete interaction history for compliance
- **Real-time Monitoring**: Live agent status and performance dashboards

#### **7. Team Sessions & Collaboration**

- **Session Management**: Multi-user concurrent sessions with isolation
- **Agent Coordination**: Task handoffs and collaborative workflows
- **Consensus Building**: Multi-agent decision making protocols
- **Conflict Resolution**: Handling disagreements between agents
- **Load Balancing**: Intelligent task distribution across agents

#### **8. Task Delegation System**
class TaskDelegator:
	- Analyze task complexity and requirements
    - Match tasks to optimal agent specializations  
    - Create execution plans with dependencies
    - Monitor progress and handle failures
    - Implement priority queuing and scheduling
    - Support parallel and sequential task execution

#### **9. Advanced Reasoning Engine**

- **Chain-of-Thought**: Step-by-step reasoning with explanations
- **Multi-hop Reasoning**: Complex inference across multiple data points
- **Causal Analysis**: Understanding cause-effect relationships in marine data
- **Uncertainty Quantification**: Confidence scores and error bounds
- **Hypothesis Generation**: Automated research question formulation

#### **10. Human-in-the-Loop Integration**

- **Approval Workflows**: Critical decisions require human confirmation
- **Expert Consultation**: Escalation to marine scientists when needed
- **Interactive Debugging**: Real-time intervention and guidance
- **Feedback Loops**: Continuous learning from human corrections
- **Collaborative Research**: Human-AI joint analysis sessions

#### **11. Evaluation & Quality Assurance**

- **Performance Metrics**: Accuracy, relevance, completeness scores
- **A/B Testing**: Compare different agent configurations
- **Regression Testing**: Ensure system stability after updates
- **Benchmark Datasets**: Standardized evaluation on marine data
- **Continuous Monitoring**: Real-time quality assessment

#### **12. Context7 Documentation Integration**

- **Fetch Agno Documentation**: Use `/agno-agi/agno-docs` for comprehensive API reference
- **Best Practices**: Implement proven patterns from Agno ecosystem
- **Advanced Features**: Leverage latest Agno capabilities and tools
- **Integration Patterns**: Proper AgentOS and multi-agent workflows

### **🚀 Implementation Strategy**
1. **Start with Context7 Research**: Fetch comprehensive Agno documentation first
2. **Architecture Design**: Create detailed system architecture with UML diagrams
3. **Core Agent Framework**: Implement base agent classes with all required features
4. **Memory Systems**: Build both long-term and short-term memory infrastructure
5. **Team Coordination**: Implement agent communication and collaboration protocols
6. **Custom Logging**: Create comprehensive logging and monitoring system
7. **Evaluation Framework**: Build robust testing and quality assurance system
8. **Integration Testing**: Ensure all components work together seamlessly

⚠️ Critical Requirements
NO UNUSED CODE: Every line must serve a purpose - implement only what's needed
PRODUCTION READY: Include proper error handling, logging, and monitoring
SCALABILITY: Design for growth - handle increasing data volumes and users
MAINTAINABILITY: Clean, well-documented, modular code architecture
PERFORMANCE: Optimize for speed and resource efficiency
SECURITY: Implement proper authentication and data protection
🔍 Success Criteria
The system must demonstrate:

✅ Seamless multi-agent collaboration on complex marine research tasks
✅ Intelligent task delegation and load balancing
✅ Robust memory management across sessions and projects
✅ Real-time monitoring and performance optimization
✅ Human-AI collaborative workflows with approval mechanisms
✅ Comprehensive evaluation and quality assurance metrics

## 🏗️ **Code Modularity & Architecture Refinement Prompt**

you must **refactor and modularize** the entire codebase to create a **clean, maintainable, enterprise-grade architecture**. This is critical for long-term sustainability and team collaboration.

### **🎯 Modular Architecture Requirements**

#### **1. Core Module Structure**
samudra_agents/
├── __init__.py
├── core/
│   ├── __init__.py
│   ├── base_agent.py          # Abstract base agent class
│   ├── agent_state.py         # Agent state management
│   ├── task_delegator.py      # Task delegation system
│   └── team_coordinator.py    # Team orchestration
├── agents/
│   ├── __init__.py
│   ├── marine_research.py     # Marine Research Agent
│   ├── data_analysis.py       # Data Analysis Agent
│   ├── technical_support.py   # Technical Support Agent
│   ├── quality_control.py     # Quality Control Agent
│   └── multimodal.py          # Multimodal Agent
├── memory/
│   ├── __init__.py
│   ├── long_term.py           # Long-term memory management
│   ├── short_term.py          # Session memory
│   ├── context_engine.py      # Context engineering
│   └── knowledge_graph.py     # Knowledge graph operations
├── collaboration/
│   ├── __init__.py
│   ├── session_manager.py     # Team sessions
│   ├── communication.py       # Inter-agent communication
│   ├── consensus.py           # Decision making
│   └── conflict_resolution.py # Conflict handling
├── reasoning/
│   ├── __init__.py
│   ├── chain_of_thought.py    # CoT reasoning
│   ├── multi_hop.py           # Multi-hop inference
│   ├── causal_analysis.py     # Causal reasoning
│   └── uncertainty.py         # Uncertainty quantification
├── human_loop/
│   ├── __init__.py
│   ├── approval_workflows.py  # Human approval system
│   ├── expert_consultation.py # Expert escalation
│   ├── interactive_debug.py   # Real-time intervention
│   └── feedback_loops.py      # Learning from humans
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py             # Performance metrics
│   ├── testing.py             # A/B testing framework
│   ├── benchmarks.py          # Benchmark datasets
│   └── quality_assurance.py   # QA automation
├── logging/
│   ├── __init__.py
│   ├── custom_logger.py       # Structured logging
│   ├── performance_monitor.py # Performance tracking
│   ├── audit_trail.py         # Audit logging
│   └── dashboard.py           # Monitoring dashboard
├── utils/
│   ├── __init__.py
│   ├── config.py              # Configuration management
│   ├── exceptions.py          # Custom exceptions
│   ├── decorators.py          # Utility decorators
│   └── helpers.py             # Helper functions
└── api/
    ├── __init__.py
    ├── routes/
    │   ├── __init__.py
    │   ├── agents.py           # Agent endpoints
    │   ├── teams.py            # Team management
    │   ├── sessions.py         # Session management
    │   └── evaluation.py       # Evaluation endpoints
    ├── middleware/
    │   ├── __init__.py
    │   ├── auth.py             # Authentication
    │   ├── logging.py          # Request logging
    │   └── rate_limiting.py    # Rate limiting
    └── schemas/
        ├── __init__.py
        ├── agent_schemas.py    # Agent data models
        ├── team_schemas.py     # Team data models
        └── response_schemas.py # Response models

#### **2. Clean Code Principles Implementation**

**A. Single Responsibility Principle**

- Each module handles ONE specific concern
- Clear separation of business logic, data access, and presentation
- No God classes or monolithic files

**B. Dependency Injection**
#Example structure for clean dependency management
class AgentFactory:
    def __init__(self, config: Config, logger: Logger, memory: MemoryManager):
        self.config = config
        self.logger = logger
        self.memory = memory
    
    def create_marine_research_agent(self) -> MarineResearchAgent:
        return MarineResearchAgent(
            config=self.config.marine_research,
            logger=self.logger,
            memory=self.memory,
            knowledge_base=self.knowledge_base
        )

**C. Interface Segregation**
# Create specific interfaces for different capabilities
from abc import ABC, abstractmethod

class ReasoningCapable(ABC):
    @abstractmethod
    def reason(self, query: str, context: Dict) -> ReasoningResult: pass

class MemoryCapable(ABC):
    @abstractmethod
    def store_memory(self, memory: Memory) -> bool: pass
    @abstractmethod
    def retrieve_memory(self, query: str) -> List[Memory]: pass

class CollaborationCapable(ABC):
    @abstractmethod
    def communicate(self, message: Message, target_agent: str) -> Response: pass

#### **3. Configuration Management**
# config/settings.py
from pydantic import BaseSettings
from typing import Dict, Any

class AgentConfig(BaseSettings):
    model_id: str = "openai/gpt-oss-120b"
    max_tokens: int = 4096
    temperature: float = 0.7
    
class DatabaseConfig(BaseSettings):
    qdrant_url: str = "http://localhost:6333"
    sqlite_path: str = "agent_storage/marine_agents.db"
    
class LoggingConfig(BaseSettings):
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
class Settings(BaseSettings):
    agents: AgentConfig = AgentConfig()
    database: DatabaseConfig = DatabaseConfig()
    logging: LoggingConfig = LoggingConfig()

#### **4. Error Handling & Exception Architecture**
# utils/exceptions.py
class SamudraAgentException(Exception):
    """Base exception for all agent-related errors"""
    pass

class AgentInitializationError(SamudraAgentException):
    """Raised when agent fails to initialize"""
    pass

class MemoryError(SamudraAgentException):
    """Raised when memory operations fail"""
    pass

class CollaborationError(SamudraAgentException):
    """Raised when agent collaboration fails"""
    pass

class ContextEngineError(SamudraAgentException):
    """Raised when context processing fails"""
    pass

#### **5. Testing Architecture**
tests/
├── __init__.py
├── unit/
│   ├── test_agents/
│   ├── test_memory/
│   ├── test_reasoning/
│   └── test_collaboration/
├── integration/
│   ├── test_agent_teams/
│   ├── test_workflows/
│   └── test_api/
├── e2e/
│   ├── test_complete_workflows/
│   └── test_user_scenarios/
├── fixtures/
│   ├── sample_data/
│   └── mock_responses/
└── conftest.py

#### **6. Documentation Requirements**

**A. Code Documentation**

- Comprehensive docstrings for all classes and methods
- Type hints throughout the codebase
- Inline comments for complex logic
- README files for each major module

**B. API Documentation**

- OpenAPI/Swagger documentation for all endpoints
- Usage examples for each API endpoint
- Integration guides for developers

**C. Architecture Documentation**

- System architecture diagrams
- Data flow diagrams
- Sequence diagrams for complex workflows

#### **7. Performance & Monitoring Modules**

**A. Performance Monitoring**
#logging/performance_monitor.py
class PerformanceMonitor:
    def measure_agent_response_time(self, agent_id: str, task_type: str):
        # Implementation for measuring response times
        
    def track_memory_usage(self, component: str):
        # Implementation for memory usage tracking
        
    def monitor_collaboration_efficiency(self, team_session_id: str):
        # Implementation for team efficiency metrics

**B. Health Checks**
#core/health_checker.py
class HealthChecker:
    def check_agent_health(self, agent_id: str) -> HealthStatus:
        # Implementation for agent health monitoring
        
    def check_memory_system_health(self) -> HealthStatus:
        # Implementation for memory system monitoring
        
    def check_collaboration_system_health(self) -> HealthStatus:
        # Implementation for collaboration system monitoring

### **🚀 Refactoring Strategy**

#### **Phase 1: Core Infrastructure**

1. Create the module structure and base classes
2. Implement configuration management
3. Set up logging and monitoring infrastructure
4. Create custom exception hierarchy

#### **Phase 2: Agent Modularization**

1. Extract each agent into its own module
2. Implement clean interfaces and abstractions
3. Add proper dependency injection
4. Create agent factory patterns

#### **Phase 3: System Integration**

1. Modularize memory management
2. Separate collaboration logic
3. Extract reasoning engines
4. Implement human-in-the-loop modules

#### **Phase 4: API & Testing**

1. Restructure API endpoints
2. Add comprehensive test suite
3. Implement monitoring and health checks
4. Create documentation

Begin by fetching the latest Agno documentation using Context7, then implement this comprehensive multi-agent system step by step. Focus on creating a production-ready platform that marine scientists can rely on for critical research tasks.