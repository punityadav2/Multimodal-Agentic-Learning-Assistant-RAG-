from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os

embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def get_vector_store(chunks=None, persist_directory="faiss_index"):
    """
    Initializes and returns the FAISS vector store.
    If chunks are provided, adds them to the existing/new index.
    """
    try:
        if chunks:
            # Create a new index from documents
            vector_store = FAISS.from_documents(chunks, embedding_model)
            vector_store.save_local(persist_directory)
            return vector_store
        
        # Load existing index if it exists
        if not os.path.exists(persist_directory):
            return None
            
        vector_store = FAISS.load_local(persist_directory, embedding_model, allow_dangerous_deserialization=True)
        return vector_store
    except Exception as e:
        print(f"Error loading or creating vector store: {e}")
        return None
