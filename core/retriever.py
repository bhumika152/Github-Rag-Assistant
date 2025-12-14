"""
RAG retriever using simple numpy for vector similarity search
Avoids FAISS if there are installation issues
"""
import numpy as np
from typing import List, Tuple
from core.code_parser import CodeDocument
from core.embeddings import EmbeddingsGenerator
from config.settings import Settings
from utils.logger import logger

class RAGRetriever:
    """Retrieve relevant code documents using vector similarity"""
    
    def __init__(self):
        self.embeddings_generator = EmbeddingsGenerator()
        self.embeddings = None
        self.documents = []
    
    def build_index(self, documents: List[CodeDocument]):
        """Build index from code documents"""
        if not documents:
            raise ValueError("No documents provided for indexing")
        
        self.documents = documents
        
        # Generate embeddings
        texts = [doc.content for doc in documents]
        self.embeddings = self.embeddings_generator.generate_embeddings(texts)
        
        logger.info(f"Index built with {len(self.documents)} documents")
    
    def cosine_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity between query and documents"""
        # Normalize vectors
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-10)
        docs_norm = doc_embeddings / (np.linalg.norm(doc_embeddings, axis=1, keepdims=True) + 1e-10)
        
        # Calculate cosine similarity
        similarities = np.dot(docs_norm, query_norm)
        return similarities
    
    def retrieve(self, query: str, top_k: int = None) -> List[Tuple[CodeDocument, float]]:
        """Retrieve top-k most relevant documents for a query"""
        if self.embeddings is None:
            raise ValueError("Index not built. Call build_index() first.")
        
        if top_k is None:
            top_k = Settings.TOP_K_RESULTS
        
        # Generate query embedding
        query_embedding = self.embeddings_generator.generate_query_embedding(query)
        
        # Calculate similarities
        similarities = self.cosine_similarity(query_embedding, self.embeddings)
        
        # Get top-k indices
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        # Retrieve documents with scores
        results = []
        for idx in top_indices:
            if idx < len(self.documents):
                doc = self.documents[idx]
                similarity = float(similarities[idx])
                results.append((doc, similarity))
        
        logger.info(f"Retrieved {len(results)} documents for query")
        return results
    
    def get_context_for_query(self, query: str, top_k: int = None) -> str:
        """Get formatted context from retrieved documents"""
        results = self.retrieve(query, top_k)
        
        context_parts = []
        for idx, (doc, score) in enumerate(results, 1):
            context_parts.append(
                f"--- Document {idx} (Relevance: {score:.3f}) ---\n"
                f"File: {doc.file_path}\n"
                f"Language: {doc.language}\n"
                f"Content:\n{doc.content}\n"
            )
        
        return "\n\n".join(context_parts)