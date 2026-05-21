from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams
from fastembed import TextEmbedding, SparseTextEmbedding

class HybridVectorStore:
    def __init__(self):
        # Use :memory: for local testing
        self.client = QdrantClient(":memory:") 
        
        # FIX: Add model names here
        self.dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        self.sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")
        
        self.collection_name = "research_context"
        
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=384, distance=Distance.COSINE),
                sparse_vectors_config={"sparse": SparseVectorParams()}
            )

    def upsert_docs(self, texts: List[str]):
        if not texts: return
        # Simple upsert using documents (Qdrant handles embeddings internally with FastEmbed)
        self.client.add(
            collection_name=self.collection_name,
            documents=texts,
            ids=range(len(texts))
        )

    def search(self, query: str):
        return self.client.query_points(
            collection_name=self.collection_name,
            query=query,
            limit=3
        ).points