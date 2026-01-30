# 🏀 NBA Stats AI Agent

**A local and Agentic RAG System for NBA Analytics**

This project is a hybrid AI agent designed to bridge the gap between **quantitative real-time data** (live NBA stats) and **qualitative context** (player bios, playstyles, history). Built with **LangGraph**, **Llama 3.1**, and **FAISS**, it autonomously routes user queries to the correct tool—eliminating the need for manual context switching.

## Features

* **Autonomic Routing:** The agent analyzes semantic intent to differentiate between statistical queries (e.g., *"How many points did Steph score last night?"*) and knowledge-based queries (e.g., *"What is Steph's playstyle?"*).
* **Live Data Integration:** Connects directly to the NBA API to fetch real-time game logs. It uses **dynamic temporal logic** to automatically detect the current season (e.g., generating "2025-26" based on today's date).
* **Fuzzy Entity Matching:** Implements a custom `difflib` layer to resolve typos and nicknames (e.g., "Steph" → "Stephen Curry") before executing API calls.
* **Local RAG Pipeline:** Uses **FAISS** and **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) to retrieve and synthesize qualitative data from local text files, reducing LLM hallucinations.
* **Privacy-First:** Runs 100% locally on Apple Silicon (M-Series) using Ollama, requiring no external API keys or cloud costs.

## Architecture

The system treats the LLM as a **State Machine** rather than a chatbot.

```mermaid
graph TD
    User(User Input) --> Agent(Brain: Llama 3.1)
    Agent -->|Decision Node| Router{Intent Classifier}
    Router -->|Needs Data| Tool_Stats(NBA Live API)
    Router -->|Needs Context| Tool_RAG(Vector DB / FAISS)
    Tool_Stats -->|Game Logs| Agent
    Tool_RAG -->|Bio & History| Agent
    Agent -->|Synthesized Answer| End(User Response)
Tech Stack
Orchestration: LangGraph, LangChain

Model: Llama 3.1 (via Ollama)

Vector Database: FAISS (CPU Optimized)

Embeddings: HuggingFace sentence-transformers

Data Source: nba_api (Python client for NBA.com)

Environment: Python 3.13, macOS Silicon

⚡ Quick Start
1. Prerequisites
Python 3.11+

Ollama installed

2. Installation
Bash
# Clone the repository
git clone [https://github.com/yourusername/nba-agent.git](https://github.com/yourusername/nba-agent.git)
cd nba-agent

# Install dependencies (Strict versioning to prevent conflicts)
pip install -r requirements.txt

# Pull the Model
ollama pull llama3.1
3. Build Knowledge Base
Ingest the text data for RAG (Retrieval-Augmented Generation). Note: Currently supports steph_curry_bio.txt. Add more .txt files to data/knowledge/ to expand.

Bash
python src/build_knowledge.py
4. Run the Agent
Bash
python main.py
📂 Repository Structure
Plaintext
├── data/
│   ├── knowledge/       # Source text files (e.g., steph_curry_bio.txt)
│   └── vector_db/       # Compiled FAISS index for fast retrieval
├── src/
│   ├── tools/           # Tool definitions (nba_stats.py)
│   ├── graph.py         # Main agent logic & conditional routing
│   ├── build_knowledge.py # Vector DB ingestion script
│   └── state.py         # Type definitions for AgentState
├── requirements.txt     # Frozen dependencies
└── main.py              # CLI Entry point
Future Roadmap
Wikipedia Integration: Replace static text files with dynamic Wikipedia scraping to support all active players.

Web Search Tool: Add search capability for breaking news (trades, injuries).

Frontend: Build a Streamlit or React interface for visual charts.