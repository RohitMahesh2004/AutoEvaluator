# Auto-Eval

An agentic auto-grading pipeline using LangChain + LangGraph (A2A) + MCP Protocol.

## Overview

Auto-Eval is a sophisticated multi-agent system for automated evaluation of student answers. It leverages **Agent-to-Agent (A2A) communication** through LangGraph and exposes its functionality via the **Model Context Protocol (MCP)** server, enabling seamless integration with external systems and tools.

## Architecture
<p align="center">
<img width="1823" height="1338" alt="image" src="https://github.com/user-attachments/assets/b329b26c-9eec-4de3-aba2-c3db30263e43" />
</p>

### Agent-to-Agent (A2A) Protocol

Auto-Eval implements A2A communication using **LangGraph**, where specialized agents collaborate through a stateful graph workflow. Each agent has a specific role and communicates with others via a shared state dictionary that flows through the graph nodes.

#### Agent Pipeline

The system consists of six specialized agents that work together in a sequential pipeline:

1. **RetrieverAgent** - Retrieves relevant context passages from a knowledge base using vector similarity search
2. **ModelGeneratorAgent** - Generates a model answer and candidate rubric based on the question and retrieved context
3. **RubricGeneratorAgent** - Finalizes and refines the evaluation rubric from the candidate rubric
4. **EvaluatorAgent** - Evaluates the student answer against the model answer and rubric, providing scores and feedback
5. **ReflectorAgent** - Reflects on the evaluation quality and adjusts confidence scores
6. **Aggregator** - Aggregates all results into a final comprehensive evaluation output

#### Graph Workflow

The agents are orchestrated through a LangGraph `StateGraph` with the following flow:

```
retrieve → model → rubric → evaluate → reflect → aggregate → END
```

Each node receives the shared state, performs its specialized task, and enriches the state with its output, which is then passed to the next agent in the pipeline.

#### State Management

The shared state dictionary contains:
- Input data: `question`, `student_answer`, `top_k`
- Agent instances: `retriever`, `model_gen`, `rubric_gen`, `evaluator`, `reflector`, `aggregator`
- Intermediate results: `retrieved`, `passages_text`, `model_answer`, `rubric`, `evaluation`, `reflection`
- Final output: `result`

### Model Context Protocol (MCP)

Auto-Eval exposes its functionality through an **MCP-compliant FastAPI server**, enabling standardized access to the auto-grading capabilities via RESTful endpoints.

#### MCP Server Endpoints

The MCP server (`auto_eval.server.mcp_server`) provides three main endpoints:

1. **`POST /retrieve`** - Retrieves relevant passages for a given query
   - Request: `{ "query": str, "top_k": int }`
   - Response: Retrieval results with passages and metadata

2. **`POST /grade`** - Grades a student answer with optional context and rubric
   - Request: `{ "question": str, "student_answer": str, "context": str (optional), "candidate_rubric": str (optional) }`
   - Response: Evaluation results with rubric and feedback

3. **`POST /run`** - Executes the full auto-eval pipeline
   - Request: `{ "question": str, "student_answer": str, "top_k": int, "use_graph": bool }`
   - Response: Complete aggregated evaluation result

#### MCP Integration Benefits

- **Standardized Interface**: MCP provides a consistent protocol for tool integration
- **Modular Access**: Individual pipeline components can be accessed independently
- **External Tool Compatibility**: Enables integration with MCP-compatible clients and tools
- **Scalable Deployment**: FastAPI server can be deployed independently for production use

## Installation

### Prerequisites

- Python 3.10 or higher
- Virtual environment (recommended)

### Setup

1. Create a Python virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

2. Install the package:
   ```bash
   pip install -e .
   ```

3. Set up environment variables:
   ```bash
   export OPENAI_API_KEY="your-api-key"  # Or other LLM provider keys
   ```

   Supported LLM providers (via LangChain):
   - OpenAI (OPENAI_API_KEY)
   - Google GenAI (GOOGLE_API_KEY)
   - Other LangChain-compatible providers

## Usage

### Command Line Interface (CLI)

Run the auto-eval pipeline directly from the command line:

```bash
# Basic usage
auto-eval run --question "What is photosynthesis?" --answer "Photosynthesis is the process by which plants convert sunlight into energy."

# With custom top_k retrieval
auto-eval run --question "..." --answer "..." --top-k 10

# Using the graph-based A2A pipeline
auto-eval run --question "..." --answer "..." --use-graph
```

### MCP Server

Start the MCP server to expose the functionality via REST API:

```bash
# Start the server
uvicorn auto_eval.server.mcp_server:app --reload

# Or using the entry point
uvicorn src.auto_eval.server.mcp_server:app --reload
```

The server will be available at `http://localhost:8000` with:
- API documentation at `http://localhost:8000/docs`
- Alternative docs at `http://localhost:8000/redoc`

#### Example API Calls

```bash
# Retrieve relevant passages
curl -X POST "http://localhost:8000/retrieve" \
  -H "Content-Type: application/json" \
  -d '{"query": "photosynthesis", "top_k": 5}'

# Grade an answer
curl -X POST "http://localhost:8000/grade" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is photosynthesis?",
    "student_answer": "Photosynthesis converts sunlight to energy.",
    "context": "Additional context here..."
  }'

# Run full pipeline
curl -X POST "http://localhost:8000/run" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is photosynthesis?",
    "student_answer": "Photosynthesis converts sunlight to energy.",
    "top_k": 5,
    "use_graph": true
  }'
```

## Project Structure

```
auto-eval/
├── src/
│   └── auto_eval/
│       ├── agents/          # A2A agents (Retriever, ModelGenerator, etc.)
│       ├── core/            # Core types and configuration
│       ├── pipeline/        # LangGraph pipeline and CLI
│       └── server/          # MCP FastAPI server
├── tests/                   # Test suite
├── pyproject.toml          # Project configuration
└── README.md               # This file
```

## Key Technologies

- **LangChain**: LLM integration and orchestration
- **LangGraph**: A2A communication and stateful agent workflows
- **FastAPI**: MCP server implementation
- **MCP (Model Context Protocol)**: Standardized tool integration protocol
- **Vector Stores**: FAISS/ChromaDB for semantic retrieval
- **Pydantic**: Type-safe data models

## Development

### Running Tests

```bash
pytest
```

### Code Formatting

```bash
black src/
ruff check src/
```

## License

This project is released under the **MIT License**.  

