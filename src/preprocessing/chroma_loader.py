"""
Step 2 — Preprocess and load synthetic incidents into Chroma Vector DB.
Input:  data/synthetic_incidents/*.json
Output: Chroma Vector DB stored under data/chroma_db/
Each record stored with:
    - document (text chunk)
    - embedding vector
    - metadata (service, incident_id)
"""
import os
import json
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# Configuration
CHROMA_DB_PATH = "data/chroma_db"

def load_json_files(input_dir: str):
    """Load all JSON incident files from directory."""
    all_incidents = []
    for filename in os.listdir(input_dir):
        if filename.endswith(".json"):
            path = os.path.join(input_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                try:
                    incidents = json.load(f)
                    all_incidents.extend(incidents)
                    print(f"Loaded {len(incidents)} incidents from {filename}")
                except Exception as e:
                    print(f"Failed to read {filename}: {e}")
    return all_incidents

def preprocess_and_store(incidents: list):
    """Split, embed, and store incidents in Chroma using LangChain."""
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    
    # Initialize embedding model using LangChain wrapper
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    # Initialize text splitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300, 
        chunk_overlap=50
    )
    
    # Prepare documents for LangChain
    documents = []
    
    for incident in incidents:
        try:
            service = incident.get("service", "Unknown")
            incident_id = incident.get("incident_id", "N/A")
            
            # Combine fields for context
            text_block = (
                f"Service: {service}\n"
                f"Incident ID: {incident_id}\n"
                f"Description: {incident.get('incident_description','')}\n"
                f"Root Cause: {incident.get('root_cause_analysis','')}\n"
                f"Fixes Applied: {incident.get('fixes_applied','')}"
            )
            
            # Split text into chunks
            chunks = splitter.split_text(text_block)
            
            # Create LangChain Document objects with metadata
            for idx, chunk in enumerate(chunks):
                doc = Document(
                    page_content=chunk,
                    metadata={
                        "service": service,
                        "incident_id": incident_id,
                        "chunk_index": idx
                    }
                )
                documents.append(doc)
                
        except Exception as e:
            print(f"Error processing incident {incident_id}: {e}")
            continue
    
    # Store all documents in Chroma using LangChain
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH,
        collection_name="incident_collection"
    )
    
    print(f"Finished loading {len(incidents)} incidents into Chroma.")

def main():
    input_dir = "data/synthetic_incidents"
    print("Starting Chroma embedding & loading process...")
    incidents = load_json_files(input_dir)
    preprocess_and_store(incidents)
    print("All incidents embedded and stored in Chroma Vector DB.")

if __name__ == "__main__":
    main()