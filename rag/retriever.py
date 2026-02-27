from rag.vector_store import get_vector_store

def retrieve_context(query: str, top_k: int = 3) -> str:
    """
    Retrieves the top k most relevant document chunks for the given query.
    Returns the concatenated context string.
    """
    vector_store = get_vector_store()
    
    if not vector_store:
        return ""
        
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    docs = retriever.invoke(query)
    
    context = "\n\n---\n\n".join([doc.page_content for doc in docs])
    return context
