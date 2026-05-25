"""
rag_verifier.py

RAG = Retrieval Augmented Generation

This file checks if an LLM's answer is supported by our knowledge base.

Steps:
1. Load all facts from knowledge_base.py
2. Convert them all to vectors using our embedding model
3. Build a FAISS index (think of it as a very fast search engine for vectors)
4. When verifying a response:
   - Convert the response to a vector
   - Search the FAISS index for the most similar facts
   - Return a similarity score: how well does the response match our facts?

FAISS (Facebook AI Similarity Search) is just a library that searches
millions of vectors in milliseconds. We use it because regular search
(like Ctrl+F) doesn't work for meaning - only exact words.
"""

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from knowledge_base import KNOWLEDGE_BASE

# Load the same embedding model
# (In a real system you'd load this once and share it - here it's fine to reload)
embedder = SentenceTransformer("all-MiniLM-L6-v2")


class RAGVerifier:
    """
    A simple retrieval-based fact checker.
    
    How to use:
        verifier = RAGVerifier()
        score = verifier.verify("Neil Armstrong walked on the Moon in 1969.")
        # score will be close to 1.0 (factual)
        
        score = verifier.verify("Neil Armstrong walked on Mars in 2005.")
        # score will be low (no matching fact)
    """

    def __init__(self):
        print("Building FAISS knowledge base index...")
        self._build_index()
        print(f"Index built with {len(KNOWLEDGE_BASE)} facts.")

    def _build_index(self):
        """
        Convert all facts to vectors and build the FAISS search index.
        
        FAISS index type: IndexFlatL2
        - "Flat" means it stores all vectors as-is (no compression)
        - "L2" means it uses Euclidean distance to find nearest neighbors
        - Simple and accurate - good for learning, works for small datasets
        """
        # Convert all facts to embeddings (vectors of 384 numbers each)
        self.fact_embeddings = embedder.encode(KNOWLEDGE_BASE)

        # Get the dimension of our vectors (should be 384 for MiniLM)
        dimension = self.fact_embeddings.shape[1]

        # Create FAISS index
        self.index = faiss.IndexFlatL2(dimension)

        # Add all fact vectors to the index
        # FAISS needs float32 format
        self.index.add(self.fact_embeddings.astype(np.float32))

        # Keep a reference to the facts for later display
        self.facts = KNOWLEDGE_BASE

    def verify(self, response: str, top_k: int = 3) -> dict:
        """
        Check if a response is supported by the knowledge base.
        
        Args:
            response: The text to verify (e.g., LLM's answer)
            top_k: How many similar facts to retrieve (default 3)
        
        Returns:
            dict with:
            - rag_score: 0 to 1 (1 = well-supported, 0 = not supported)
            - top_facts: the most relevant facts found
            - distances: raw distances (lower = more similar in L2)
        
        How scoring works:
        - FAISS returns L2 distances (lower = more similar)
        - We convert distance to similarity: similarity = 1 / (1 + distance)
        - Average the top-k similarities → final RAG score
        """
        # Convert the response to a vector
        response_embedding = embedder.encode([response]).astype(np.float32)

        # Search for top_k most similar facts in the index
        distances, indices = self.index.search(response_embedding, top_k)

        # distances shape: (1, top_k) - we take the first (and only) row
        distances = distances[0]
        indices = indices[0]

        # Convert L2 distances to similarity scores
        # Distance = 0 → similarity = 1.0 (identical)
        # Distance = 2 → similarity = 0.33
        similarities = [1.0 / (1.0 + float(d)) for d in distances]

        # Average similarity = RAG score
        rag_score = float(np.mean(similarities))

        # Get the actual fact text for the top results
        top_facts = [self.facts[idx] for idx in indices if idx < len(self.facts)]

        return {
            "rag_score": round(rag_score, 4),
            "top_facts": top_facts,
            "similarity_scores": [round(s, 4) for s in similarities],
        }
