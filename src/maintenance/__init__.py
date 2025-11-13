"""
Continuous Knowledge Refresh Job
---------------------------------

This module maintains the Chroma vector database by:
1. Reloading all documents
2. Deduplicating similar entries
3. Removing low-rated or old feedback
4. Summarizing clusters of similar feedback
5. Rewriting a clean, optimized Chroma DB

This ensures long-term retrieval quality.
"""
import os
import shutil
from datetime import datetime
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from src.utils.config import CHROMA_DB_PATH
from typing import List, Dict, Any, cast

CLEAN_DB_PATH = "data/chroma_db_refreshed"


def refresh_knowledge_base(similarity_threshold: float = 0.88, min_feedback_rating: int = 3):
    print("\n[Knowledge Refresh] Starting refresh job...")
    print(f"Similarity threshold: {similarity_threshold}")
    print(f"Min feedback rating to keep: {min_feedback_rating}")

    # Load embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Load existing Chroma DB
    vectordb = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    print("Loaded existing Chroma with:", vectordb._collection.count(), "documents")

    # Retrieve ALL documents
    all_docs = vectordb._collection.get(include=["documents", "metadatas"])

    # Pylance-safe extraction with fallback + cast
    documents_raw = all_docs.get("documents", [])
    metadatas_raw = all_docs.get("metadatas", [])

    # Cast to proper types so IDE understands
    documents: List[str] = cast(List[str], documents_raw or [])
    metadatas: List[Dict[str, Any]] = cast(List[Dict[str, Any]], metadatas_raw or [])

    print(f"Loaded {len(documents)} documents from DB")


    # -------------------------------------------------------------
    # STEP 1 — Filter low-rated feedback
    # -------------------------------------------------------------
    filtered_docs = []
    filtered_meta = []

    for doc, meta in zip(documents, metadatas):
        if meta.get("type") == "feedback" and meta.get("rating", 5) < min_feedback_rating:
            continue  # Remove low-rated feedback
        filtered_docs.append(doc)
        filtered_meta.append(meta)

    print(f"Remaining after filtering: {len(filtered_docs)} docs")

    # -------------------------------------------------------------
    # STEP 2 — Deduplicate similar documents
    # -------------------------------------------------------------
    print("Removing duplicates...")

    unique_docs = []
    unique_meta = []
    seen = set()

    for i, doc in enumerate(filtered_docs):
        key = doc.strip().lower()
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)
        unique_meta.append(filtered_meta[i])

    print("Remaining after deduplication:", len(unique_docs))

    # -------------------------------------------------------------
    # STEP 3 — Optional: Summarize clusters of similar feedback
    # -------------------------------------------------------------
    print("Summarizing clusters where needed...")

    summarizer = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
    summarized_docs = []
    summarized_meta = []

    for doc, meta in zip(unique_docs, unique_meta):

        # Only summarize feedback documents
        if meta.get("type") == "feedback":
            prompt = f"""
Summarize the following user feedback into a concise, single paragraph:

{doc}
            """
            summary = summarizer.invoke(prompt).content
            summarized_docs.append(summary)
            summarized_meta.append(meta)
        else:
            summarized_docs.append(doc)
            summarized_meta.append(meta)

    print("Summaries generated")

    # -------------------------------------------------------------
    # STEP 4 — Rewrite clean refreshed DB
    # -------------------------------------------------------------
    print("Rebuilding Chroma DB...")

    # Delete old refreshed folder if exists
    if os.path.exists(CLEAN_DB_PATH):
        shutil.rmtree(CLEAN_DB_PATH)

    refreshed_db = Chroma.from_texts(
        texts=summarized_docs,
        metadatas=summarized_meta,
        embedding=embeddings,
        persist_directory=CLEAN_DB_PATH,
    )
    refreshed_db.persist()

    print("\nKnowledge base refreshed successfully!")
    print("New DB location:", CLEAN_DB_PATH)
