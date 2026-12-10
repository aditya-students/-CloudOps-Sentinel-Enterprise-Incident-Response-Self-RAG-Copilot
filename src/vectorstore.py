from functools import lru_cache
from pinecone import Pinecone, ServerlessSpec
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from src.config import get_settings

@lru_cache
def get_embeddings():
    s = get_settings()
    return HuggingFaceEmbeddings(
        model_name=s.embedding_model,
    )
    
def get_pinecone_client():
    s = get_settings()
    if not s.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is not configured")
    return Pinecone(api_key=s.pinecone_api_key)

def ensure_index():
    """Create the Pinecone index if needed and verify embedding dimension compatibility."""
    s = get_settings()
    pc = get_pinecone_client()
    existing = {x.name for x in pc.list_indexes()}

    if s.pinecone_index_name not in existing:
        pc.create_index(
            name=s.pinecone_index_name,
            dimension=s.embedding_dimension,
            metric="cosine",
            spec=ServerlessSpec(cloud=s.pinecone_cloud, region=s.pinecone_region),
        )
    else:
        desc = pc.describe_index(s.pinecone_index_name)
        existing_dimension = getattr(desc, "dimension", None)
        if existing_dimension is None and isinstance(desc, dict):
            existing_dimension = desc.get("dimension")
        if existing_dimension and int(existing_dimension) != s.embedding_dimension:
            raise RuntimeError(
                f"Pinecone index '{s.pinecone_index_name}' has dimension {existing_dimension}, "
                f"but {s.embedding_model} is configured for {s.embedding_dimension}. "
                "Use a new index name or recreate the index with the correct dimension."
            )

    return pc.Index(s.pinecone_index_name)

def get_vector_store():
    s = get_settings()
    index = ensure_index()
    return PineconeVectorStore(
        index=index,
        embedding=get_embeddings(),
        namespace=s.pinecone_namespace,
    )
    
    
def get_retriever():
    s = get_settings()
    return get_vector_store().as_retriever(search_kwargs={"k": s.top_k})



def retrieve_with_scores(query: str, k: int = None):
    """
    Retrieve documents from Pinecone along with their raw scores.

    This function is intended for evaluation and benchmarking.
    It does not modify the existing Self-RAG retriever.
    """
    s = get_settings()

    if k is None:
        k = s.top_k

    if k <= 0:
        raise ValueError("k must be greater than zero")

    vector_store = get_vector_store()

    results = vector_store.similarity_search_with_score(
        query,
        k=k,
    )

    retrieved_documents = []

    for document, score in results:
        metadata = document.metadata or {}

        document_name = (
            metadata.get("document_name")
            or metadata.get("source")
            or metadata.get("title")
            or "unknown"
        )

        retrieved_documents.append({
            "document_name": str(document_name),
            "score": float(score),
            "metadata": metadata,
        })

    return retrieved_documents
