# ⚖️ Legal Multi-Agent RAG System

A scalable, production-ready **Legal AI System** that leverages
**Multi-Agent Architecture + Retrieval-Augmented Generation (RAG)** to
process, analyze, and answer queries over Indian legal documents with
high accuracy.

------------------------------------------------------------------------

## 🚀 Overview

This project simulates a **legal assistant system** powered by multiple
intelligent agents. It combines: - Vector-based retrieval (semantic
search) - Vectorless retrieval (BM25 / keyword search) - Hybrid search
strategies - Agent-based orchestration

------------------------------------------------------------------------

## 🧠 Key Features

### 🔹 Multi-Agent Architecture

-   Retriever Agent → Handles document fetching\
-   Ranker Agent → Scores and prioritizes results\
-   Generator Agent → Produces final legal responses\
-   Coordinator Agent → Manages workflow

### 🔹 Hybrid Retrieval System

-   Vector Database (semantic search using embeddings)\
-   Vectorless Database (BM25 keyword search)\
-   Hybrid Mode combining both

### 🔹 Legal Dataset Support

-   Contracts\
-   Agreements\
-   Policies\
-   Indian legal documentation

------------------------------------------------------------------------

## 🏗️ Tech Stack

-   Backend: FastAPI\
-   LLM: OpenAI GPT Models\
-   Embeddings: OpenAI / Sentence Transformers\
-   Vector DB: FAISS / Chroma\
-   Vectorless DB: BM25\
-   Frontend (optional): WebSocket + Mic

------------------------------------------------------------------------

## ⚙️ System Architecture

User Query → Coordinator Agent → Retriever → (Vector + BM25) → Ranker →
Generator → Final Response

------------------------------------------------------------------------

## 🔍 How It Works

1.  Documents are chunked and embedded\
2.  Stored in vector DB + BM25 index\
3.  Query hits both systems\
4.  Results are ranked\
5.  LLM generates final answer

------------------------------------------------------------------------

## 📂 Project Structure

legal-multi-agent/ ├── app/ │ ├── agents/ │ ├── db/ │ ├── routes/ │ └──
utils/ ├── data/ ├── notebooks/ ├── requirements.txt └── README.md

------------------------------------------------------------------------

Run:

``` bash
uvicorn app.main:app --reload
```

------------------------------------------------------------------------

## 📈 Future Improvements

-   Fine-tuned legal LLM\
-   Citation-based answers\
-   Multilingual support

------------------------------------------------------------------------

## 📜 License

Educational and research purposes only.
