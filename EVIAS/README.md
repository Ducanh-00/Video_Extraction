# 🕵️ EVIAS: Enhanced Video Intelligence & Analysis System

![Python](https://img.shields.io/badge/Python-3.12-blue?style=for-the-badge&logo=python)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Computer_Vision-yellow?style=for-the-badge&logo=ultralytics)
![Llama 3](https://img.shields.io/badge/Llama_3.1-Local_LLM-purple?style=for-the-badge&logo=meta)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-blue?style=for-the-badge&logo=postgresql)
![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-red?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red?style=for-the-badge&logo=streamlit)

**EVIAS** is an end-to-end, privacy-first AI video surveillance system. It combines state-of-the-art Computer Vision (Object Detection & Tracking) with a Local Large Language Model (LLM) Agent to allow users to interact with their security camera data using natural language. 

Built entirely for local, offline execution, EVIAS costs $0 in API fees and guarantees 100% data privacy.

---

## ✨ Key Features

1. **Robust Computer Vision Pipeline:**
   - Custom fine-tuned **YOLOv8** model for precise pedestrian/object detection.
   - **BoTSORT** tracking to assign persistent IDs across frames.
2. **Event-Driven Architecture:**
   - **RabbitMQ** handles message queuing, decoupling the video processing pipeline from the database insertion to ensure real-time performance.
3. **Dual Database System:**
   - **PostgreSQL**: Stores structured metadata (Timestamps, Track IDs, Confidence) for exact statistical queries.
   - **Qdrant**: Stores text embeddings for Semantic Search (Retrieval-Augmented Generation / RAG).
4. **Local Tool-Calling AI Agent:**
   - Powered by **Llama 3.1 (8B)** running locally via **Ollama**.
   - Orchestrated using **LangGraph** to act as a reactive Agent capable of executing custom Python tools.
   - Translates human queries (e.g., *"How many unique people are there?"*) into precise Database actions.
5. **Interactive Web Dashboard:**
   - A beautiful **Streamlit** UI integrating system overviews and a ChatGPT-style conversational interface.

---

## 🏗️ Architecture

```mermaid
graph TD
    A[Video Stream / IP Camera] -->|Frames| B(Vision Module: YOLOv8 + BoTSORT)
    B -->|Metadata| C{RabbitMQ}
    C -->|Worker Queue| D[PostgreSQL]
    C -->|Vector Queue| E[Qdrant DB]
    
    F[User] <-->|Chat & View Stats| G[Streamlit Dashboard]
    G <-->|Prompt + Context| H(LangGraph AI Agent)
    H -->|Tool Calling| D
    H -->|Semantic Search| E
    H <-->|Inference| I[Ollama: Llama 3.1]
```

---

## 🚀 Getting Started

### 1. Prerequisites
- **Python 3.10+**
- **Docker & Docker Compose** (for RabbitMQ, Postgres, and Qdrant)
- **Ollama** installed on your host machine.

### 2. Infrastructure Setup
Start the required databases and message broker using Docker:
```bash
docker-compose up -d
```

### 3. Python Environment
Clone the repo and install dependencies:
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
```
*(Make sure to install `streamlit`, `langgraph`, `langchain-ollama`, `qdrant-client`, `sqlalchemy`, and `ultralytics`)*

### 4. Run Local LLM
Ensure Ollama is running and download the Llama 3.1 model:
```bash
ollama run llama3.1
```

---

## 🎮 Usage

### Start the Video Processing Pipeline
To start analyzing video files and pushing data into the databases:
```bash
python main_producer.py
```

### Launch the EVIAS Web Dashboard
To interact with the AI Agent:
```bash
python -m streamlit run app.py
```
*Navigate to `http://localhost:8501` in your browser.*

---

## 💬 Example Prompts

Once the dashboard is running, try asking the AI:
- *"How many unique people are there in the database?"*
- *"Can you tell me the total number of events recorded?"*
- *"Search for events about pedestrians during daytime."*

---

## 🛠️ Tech Stack Details
- **LangGraph** for Agentic Workflow (ReAct implementation).
- **Sentence-Transformers** (`all-MiniLM-L6-v2`) for generating vector embeddings.
- **SQLAlchemy** for ORM interactions.

---

*Built with ❤️ for a safer, smarter surveillance future.*
