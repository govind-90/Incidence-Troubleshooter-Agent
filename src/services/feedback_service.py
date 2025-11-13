"""
Handles storing and retrieving user feedback for the Incidence Troubleshooter.
Stores feedback as new documents in the same Chroma DB for contextual learning.
"""

from datetime import datetime
from typing import Optional
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from src.utils.config import CHROMA_DB_PATH

def save_feedback(query: str, resolution: str, critique: str, rating: int, comments: Optional[str] = None):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=CHROMA_DB_PATH, embedding_function=embeddings)

    feedback_doc = f"""
USER FEEDBACK RECORD
====================
Incident Query: {query}
Rating: {rating}/5
User Comments: {comments or 'N/A'}
Resolution Summary:
{resolution}
Critique Summary:
{critique}
Timestamp: {datetime.utcnow().isoformat()}
"""
    vectordb.add_texts([feedback_doc], metadatas=[{"type": "feedback", "rating": rating}])
    print("Feedback successfully stored in Chroma DB.")
