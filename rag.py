import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

import warnings
warnings.filterwarnings("ignore")

from transformers import logging
logging.set_verbosity_error()

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import subprocess
# ----------------------------
# 1. Load Documents
# ----------------------------
def load_documents(folder_path):
    documents = []
    for file in os.listdir(folder_path):
        if file.endswith(".txt"):
            with open(os.path.join(folder_path, file), "r", encoding="utf-8") as f:
                documents.append(f.read())
    return documents


# ----------------------------
# 2. Chunk Documents
# ----------------------------
def chunk_text(text, chunk_size=300, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# ----------------------------
# 3. Create Embeddings
# ----------------------------
model = SentenceTransformer("all-MiniLM-L6-v2")

def create_embeddings(chunks):
    embeddings = model.encode(chunks)
    return np.array(embeddings)


# ----------------------------
# 4. Create FAISS Index
# ----------------------------
def create_faiss_index(embeddings):
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index

# ----------------------------
# 5. Retrieve Top-K Chunks
# ----------------------------
def retrieve(query, index, chunks, k=3):
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), k)
    retrieved_chunks = [chunks[i] for i in indices[0]]
    return retrieved_chunks

# ----------------------------
# 6. Generate Answer using Ollama
# ----------------------------
def generate_answer(context, question):
    prompt = f"""
You are an assistant answering questions based only on the provided university handbook context.

Context:
{context}

Question:
{question}

Answer clearly based only on the context.
"""

    result = subprocess.run(
        ["ollama", "run", "llama3"],
        input=prompt,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="ignore"
    )
    return result.stdout

# ----------------------------
# Main
# ----------------------------
if __name__ == "__main__":

    print("Loading documents...")
    documents = load_documents("documents")

    all_chunks = []
    for doc in documents:
        chunks = chunk_text(doc)
        all_chunks.extend(chunks)

    print("Creating embeddings...")
    embeddings = create_embeddings(all_chunks)

    print("Building FAISS index...")
    index = create_faiss_index(embeddings)

    print("\nRAG system ready! Ask a question.\n")

    while True:
        question = input("Enter your question: ")

        retrieved_chunks = retrieve(question, index, all_chunks)

        print("\nRetrieved Chunks (Preview):")
        for i, chunk in enumerate(retrieved_chunks):
            print(f"\nChunk {i+1}:")
            print(chunk[:200] + "...")
            context = "\n".join(retrieved_chunks)

        answer = generate_answer(context, question)

        print("\nFinal Answer:")
        print(answer)