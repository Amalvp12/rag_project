Retrieval-Augmented Generation (RAG) System

📌 Project Overview

This project implements a simple Retrieval-Augmented Generation (RAG) system that answers questions based on a custom University Examination Policy Handbook.

The system:

Loads multiple text documents

Splits them into overlapping chunks

Converts chunks into embeddings

Stores embeddings in a FAISS index

Retrieves relevant chunks based on a query

Uses a local LLM (Llama3 via Ollama) to generate answers grounded in retrieved context

⚙ Architecture

Document Loading

Text Chunking (300 characters with 50 overlap)

Embedding Generation (SentenceTransformer – all-MiniLM-L6-v2)

Similarity Search (FAISS – L2 distance)

Context-Augmented Generation (Llama3 via Ollama)

🧠 Design Choices

Chunk Size: 300, Overlap: 50

Ensures semantic coherence while maintaining good retrieval granularity.

Embedding Model: all-MiniLM-L6-v2

Lightweight, fast, and effective for semantic similarity tasks.

Similarity Metric: FAISS L2

Efficient and suitable for small-to-medium datasets.

Top-k Retrieval: 3

Provides sufficient context without overwhelming the LLM.

LLM: Llama3 (Local via Ollama)

Chosen to avoid external API dependency and enable fully local RAG implementation.

▶ How to Run

python -m venv rag_env
rag_env\Scripts\activate
pip install -r requirements.txt
python rag.py