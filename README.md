# Incidence Troubleshooter Agent  
### A Generative AI–Powered SDLC Incident Resolution Assistant  
Built with **Gemini Flash**, **LangChain**, **ChromaDB**, **HuggingFace Embeddings**, and **Streamlit**

---

## Overview

This project implements an **AI-powered incident troubleshooting assistant** designed for an e-commerce system consisting of:

- **Customer-Service**
- **Product-Service**
- **Order-Service**

It uses:
- **Generative AI (Gemini Flash)** to propose and critique resolutions  
- **Chroma Vector Database** to store incident logs & user feedback  
- **LangChain Agents** for iterative reasoning  
- **Streamlit** for an interactive UI  
- **Continuous Knowledge Refresh** to keep the vector store optimized  

The system retrieves similar incidents, generates resolutions, critiques them, refines outputs, and learns from user feedback over time.

---

##  Features

### 1. Synthetic Troubleshooting Log Generation  
Generate:
- 50 incidents per service (150 total)  
- 10 cross-cutting incidents  
Each with:
- Description  
- Root Cause Analysis  
- Fix Applied  

Stored into ChromaDB with embeddings via `HuggingFaceEmbeddings`.

---

###  2. Vector Search with Chroma DB  
Documents are:
- Tokenized  
- Chunked  
- Embedded  
- Stored in ChromaDB  

Supports:
- High-accuracy semantic search  
- Feedback-aware ranking  
- Retrieval re-weighting using user ratings  

---

###  3. AI Resolver Agent  
Uses **Gemini Flash** + LangChain to generate:

- **Summary**  
- **Root Cause**  
- **Fix**  
- **Verification Steps**  
- **Risks**  

The agent uses **context retrieved from Chroma** (incidents + feedback).

---

###  4. Critique Agent  
A second LLM persona evaluates the resolver’s output:

- Summarizes  
- Highlights strengths  
- Lists issues  
- Suggests improvements  
- Produces a refined version  

---

###  5. Multi-Iteration Agent Loop  
Resolver → Critique → Refinement runs for **N iterations** using LangChain `RunnableSequence`.

The loop:
- Is fully configurable  
- Uses previous critique as feedback for next iteration  
- Produces a polished final output  

---

###  6. Streamlit UI  
A clean web-based interface where users can:

- Enter new incident queries  
- Select K (top similar incidents)  
- Select number of refinement iterations  
- View final multi-iteration report  
- Submit star rating + textual feedback  

Feedback is stored in Chroma for future learning.

---

###  7. Feedback-aware Retrieval  
Every retrieval request considers:

- Incident documents  
- Human feedback documents  

Higher-rated feedback gains **slightly higher semantic weight**, improving future resolutions.

---

###  8. Continuous Knowledge Refresh (Maintenance Task)

A background maintenance job that:

- Removes low-rated feedback  
- Deduplicates documents  
- Summarizes repetitive feedback  
- Rewrites a clean, refreshed Chroma DB  
- Keeps vector store scalable & relevant  

---

## 📁 Project Structure

incidence_troubleshooter/
│
├── app/
│ └── main_app.py # Streamlit UI
│
├── src/
│ ├── agents/
│ │ └── agent_loop.py # Resolver–Critique iterative agent loop
│ │
│ ├── services/
│ │ ├── gemini_service.py # Gemini wrapper (optional)
│ │ ├── vector_search_service.py # Feedback-aware semantic search
│ │ └── feedback_service.py # Save user feedback to Chroma
│ │
│ ├── maintenance/
│ │ └── knowledge_refresh.py # Continuous knowledge refresh pipeline
│ │
│ ├── utils/
│ │ └── config.py # Paths, constants
│ │
│ └── init.py
│
├── data/
│ └── chroma_db/ # Persistent vector store
│
├── .env # GEMINI_API_KEY
├── requirements.txt
└── README.md
---

## ⚙️ Setup Instructions

### 1️. Create virtual environment
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

### 2️. Install dependencies
pip install -r requirements.txt

### 3️. Add .env file
GEMINI_API_KEY=your_key_here

### 4️. Run Streamlit UI
streamlit run app/main_app.py
