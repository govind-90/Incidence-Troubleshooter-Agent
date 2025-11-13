from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# 1. Create the embeddings object (using the same SBERT model)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 2. Connect to (or load) the Chroma vector store
# Path to the existing Chroma DB directory, or use persist_directory as per your app
db = Chroma(
    persist_directory="data/chroma_db", 
    embedding_function=embeddings,
    collection_name="incident_collection",
)

# 3. Perform the search
query = "checkout API timeout issue"
results = db.similarity_search_with_score(query, k=3)  # Returns documents with scores

print("🔎 Top Matches:")
for doc, score in results:
    meta = doc.metadata
    print(f"Service: {meta['service']} | Incident: {meta['incident_id']}")
    print(doc.page_content)
    print("-" * 60)
