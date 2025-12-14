"""
Vector embeddings generation using Google Gemini API
This avoids PyTorch dependencies that cause DLL issues on Windows
"""
import numpy as np
import google.generativeai as genai
from typing import List
from config.settings import Settings
from utils.logger import logger
import time

class EmbeddingsGenerator:
    """Generate and manage vector embeddings using Gemini API"""
    
    def __init__(self):
        logger.info("Initializing Gemini embeddings model...")
        genai.configure(api_key=Settings.GEMINI_API_KEY)
        self.model_name = "models/text-embedding-004"
        self.embedding_dimension = 768  # Gemini embedding dimension
        logger.info(f"Embedding dimension: {self.embedding_dimension}")
    
    def generate_embeddings(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """Generate embeddings for a list of texts using Gemini API"""
        try:
            logger.info(f"Generating embeddings for {len(texts)} documents...")
            embeddings = []
            
            # Process in batches to avoid rate limits
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                logger.info(f"Processing batch {i//batch_size + 1}/{(len(texts)-1)//batch_size + 1}")
                
                batch_embeddings = []
                for text in batch:
                    try:
                        # Generate embedding for single text
                        result = genai.embed_content(
                            model=self.model_name,
                            content=text,
                            task_type="retrieval_document"
                        )
                        batch_embeddings.append(result['embedding'])
                        
                        # Small delay to avoid rate limits
                        time.sleep(0.05)
                        
                    except Exception as e:
                        logger.warning(f"Error generating embedding, using zero vector: {e}")
                        # Use zero vector as fallback
                        batch_embeddings.append([0.0] * self.embedding_dimension)
                
                embeddings.extend(batch_embeddings)
            
            embeddings_array = np.array(embeddings, dtype='float32')
            logger.info(f"Generated embeddings with shape: {embeddings_array.shape}")
            return embeddings_array
            
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for a single query"""
        try:
            result = genai.embed_content(
                model=self.model_name,
                content=query,
                task_type="retrieval_query"
            )
            embedding = np.array(result['embedding'], dtype='float32')
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating query embedding: {e}")
            raise