"""
confidence_scorer.py

This file has two scoring methods:

1. Self-Consistency Score:
   - Ask the LLM the same question N times (we use 5)
   - Convert all answers to vectors (numbers) using a sentence embedding model
   - Calculate cosine similarity between every pair of answers
   - If all answers are similar → high confidence (probably factual)
   - If answers are all different → low confidence (probably hallucinating)

2. Entropy Score:
   - Entropy measures "how uncertain" something is
   - We simulate this by looking at how spread out / different the answers are
   - High entropy = very uncertain = likely hallucinating
   - Low entropy = very certain = likely factual

These are combined into one final confidence score between 0 and 1.
"""

import numpy as np
from sentence_transformers import SentenceTransformer

# Load the embedding model once (it converts text to numbers)
# "all-MiniLM-L6-v2" is a small, fast model - good for learning purposes
print("Loading embedding model... (this takes a few seconds on first run)")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
print("Embedding model loaded!")


def cosine_similarity(vec_a, vec_b):
    """
    Cosine similarity between two vectors.
    
    Think of it like this: if two sentences point in the same direction
    in a 384-dimensional space, they mean the same thing.
    
    Formula: cos(θ) = (A · B) / (|A| × |B|)
    Result: 0 = completely different, 1 = identical meaning
    """
    dot_product = np.dot(vec_a, vec_b)
    magnitude_a = np.linalg.norm(vec_a)
    magnitude_b = np.linalg.norm(vec_b)

    # Avoid division by zero
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def self_consistency_score(responses: list[str]) -> float:
    """
    Calculate how consistent a list of responses are with each other.
    
    Steps:
    1. Convert each response to a TF-IDF vector
    2. Calculate cosine similarity for every pair
    3. Average all similarities → that's our confidence score
    
    Example:
    - 5 responses all saying "Neil Armstrong" → similarity ~0.95 → high confidence
    - 5 responses each saying something different → similarity ~0.3 → low confidence
    """
    if len(responses) < 2:
        return 0.5  # Can't measure consistency with only 1 response

    # Step 1: Convert all responses to TF-IDF vectors
    vectorizer = TfidfVectorizer(lowercase=True, stop_words='english')
    embeddings = vectorizer.fit_transform(responses).toarray()

    # Step 2: Calculate all pairwise similarities using sklearn
    similarities = []
    for i in range(len(embeddings)):
        for j in range(i + 1, len(embeddings)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            similarities.append(sim)

    # Step 3: Average similarity = confidence score
    avg_similarity = float(np.mean(similarities))
    return avg_similarity


def entropy_score(responses: list[str]) -> float:
    """
    Calculate confidence based on how "spread out" the responses are.
    
    Entropy formula: H = -Σ p(x) log p(x)
    
    We simulate probability distribution by:
    1. Embedding all responses
    2. Computing average similarity to the centroid (center point)
    3. The more spread out they are, the higher the entropy (lower confidence)
    
    Returns a confidence score (0 = uncertain, 1 = very certain)
    """
    if len(responses) < 2:
        return 0.5

    # Convert responses to vectors
    embeddings = embedder.encode(responses)

    # Find the centroid (average vector = "center" of all responses)
    centroid = np.mean(embeddings, axis=0)

    # How far is each response from the center?
    distances = [cosine_similarity(emb, centroid) for emb in embeddings]

    # Average distance from centroid → proxy for entropy
    avg_distance = float(np.mean(distances))

    # High avg_distance = responses all agree with center = low entropy = high confidence
    return avg_distance


def calculate_confidence(responses: list[str]) -> dict:
    """
    Combine both scores into a final confidence score.
    
    We give equal weight to both methods (50/50).
    You can adjust these weights if one method works better for your use case.
    
    Returns a dict with individual scores and the combined score.
    """
    sc_score = self_consistency_score(responses)
    ent_score = entropy_score(responses)

    # Combine: 50% self-consistency, 50% entropy
    combined = 0.5 * sc_score + 0.5 * ent_score

    return {
        "self_consistency": round(sc_score, 4),
        "entropy_based": round(ent_score, 4),
        "combined_confidence": round(combined, 4),
    }
