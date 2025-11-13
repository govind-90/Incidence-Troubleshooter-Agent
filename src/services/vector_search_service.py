"""
Enhanced Chroma vector search service with feedback integration.

Retrieves both incident and user feedback documents to improve contextual accuracy.
Feedback entries with higher ratings are weighted slightly higher during retrieval.
"""

from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.utils.config import CHROMA_DB_PATH

def get_vectorstore():
    """Load Chroma Vector Store."""
    print("Loading Chroma Vector Store from:", CHROMA_DB_PATH)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)
    return vectordb


def query_similar_incidents(query: str, k: int = 5):
    """
    Retrieve similar incidents AND feedback entries for a new query.

    1. Perform similarity search across all Chroma docs.
    2. Prefer feedback documents with higher ratings.
    3. Return merged context string and metadata.
    """
    vectordb = get_vectorstore()
    print(f"Performing feedback-aware similarity search for query: '{query}'")

    # Fetch more results initially (to allow re-ranking)
    raw_results = vectordb.similarity_search_with_relevance_scores(query, k=k * 2)

    if not raw_results:
        print("No relevant documents found in Chroma DB.")
        return {"context": "", "sources": []}

    # Apply re-ranking based on metadata (if type == feedback)
    ranked_results = []
    for doc, score in raw_results:
        meta = doc.metadata or {}
        base_score = score

        # Feedback weighting: prefer higher-rated feedback slightly
        if meta.get("type") == "feedback":
            rating = int(meta.get("rating", 3))
            base_score += (rating - 3) * 0.02  # small bump per star above 3

        ranked_results.append((doc, base_score))

    # Sort descending by weighted score
    ranked_results.sort(key=lambda x: x[1], reverse=True)

    # Keep top-k
    top_results = ranked_results[:k]

    # Combine context
    context_blocks = []
    sources = []
    for doc, score in top_results:
        section_header = "[Feedback]" if doc.metadata.get("type") == "feedback" else "[Incident]"
        context_blocks.append(f"{section_header}\n{doc.page_content.strip()}")
        sources.append({
            "type": doc.metadata.get("type", "incident"),
            "score": round(score, 3),
            "rating": doc.metadata.get("rating", None)
        })

    merged_context = "\n\n---\n\n".join(context_blocks)
    print(f"Retrieved {len(top_results)} documents (including feedback if available).")

    return {"context": merged_context, "sources": sources}
