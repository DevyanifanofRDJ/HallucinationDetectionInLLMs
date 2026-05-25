"""
detector.py

This is the MAIN logic file - the "brain" of the system.

It combines two scores:
    1. Confidence Score (from confidence_scorer.py) - how consistent are the LLM's answers?
    2. RAG Score (from rag_verifier.py)             - does the answer match our knowledge base?

Final formula (from the paper):
    Final = alpha × Confidence + beta × RAG

Best configuration from the paper:
    alpha = 0.7 (trust self-consistency more)
    beta  = 0.3 (use RAG as supporting evidence)

If Final score > threshold (0.5) → FACTUAL
If Final score ≤ threshold (0.5) → HALLUCINATED
"""

from confidence_scorer import calculate_confidence
from rag_verifier import RAGVerifier

# Initialize RAG verifier once (builds FAISS index)
rag_verifier = RAGVerifier()


class HallucinationDetector:
    """
    The main detector class.
    
    Usage:
        detector = HallucinationDetector()
        result = detector.detect(
            question="Who first walked on the Moon?",
            responses=["Neil Armstrong", "Neil Armstrong", "Neil Armstrong",
                      "Buzz Aldrin", "Neil Armstrong"]
        )
    """

    def __init__(self, alpha: float = 0.7, beta: float = 0.3, threshold: float = 0.5):
        """
        Args:
            alpha:     Weight for confidence score (0 to 1)
            beta:      Weight for RAG score (0 to 1)
            threshold: Decision boundary - scores above this = factual
        
        Note: alpha + beta should equal 1.0
        Best config from paper: alpha=0.7, beta=0.3
        """
        self.alpha = alpha
        self.beta = beta
        self.threshold = threshold

    def detect(self, question: str, responses: list[str]) -> dict:
        """
        Detect if the LLM responses contain hallucination.
        
        Args:
            question:  The original question asked to the LLM
            responses: List of N responses from the LLM (same question, asked N times)
        
        Returns:
            A dict with:
            - is_hallucinated: True/False
            - final_score:     0 to 1 (higher = more confident it's factual)
            - confidence_scores: breakdown from confidence_scorer
            - rag_result:       breakdown from rag_verifier
            - verdict:          Human-readable label
            - explanation:      Simple explanation of why
        """

        # --- Step 1: Calculate confidence score ---
        # How consistent are the N responses with each other?
        confidence_scores = calculate_confidence(responses)
        conf_score = confidence_scores["combined_confidence"]

        # --- Step 2: RAG verification ---
        # Use the most common/first response to check against knowledge base
        primary_response = responses[0]  # or you could use the most frequent one
        rag_result = rag_verifier.verify(primary_response)
        rag_score = rag_result["rag_score"]

        # --- Step 3: Combine scores ---
        # Formula from the paper: Final = alpha × Conf + beta × RAG
        final_score = (self.alpha * conf_score) + (self.beta * rag_score)
        final_score = round(final_score, 4)

        # --- Step 4: Make decision ---
        is_hallucinated = final_score <= self.threshold

        # --- Step 5: Build explanation ---
        if is_hallucinated:
            verdict = "⚠️  HALLUCINATED"
            explanation = (
                f"The responses were inconsistent (confidence={conf_score:.2f}) "
                f"and/or not well-supported by the knowledge base (RAG={rag_score:.2f}). "
                f"Final score {final_score:.2f} ≤ threshold {self.threshold}."
            )
        else:
            verdict = "✅  FACTUAL"
            explanation = (
                f"The responses were consistent (confidence={conf_score:.2f}) "
                f"and supported by the knowledge base (RAG={rag_score:.2f}). "
                f"Final score {final_score:.2f} > threshold {self.threshold}."
            )

        return {
            "question": question,
            "primary_response": primary_response,
            "is_hallucinated": is_hallucinated,
            "final_score": final_score,
            "verdict": verdict,
            "explanation": explanation,
            "confidence_scores": confidence_scores,
            "rag_result": rag_result,
            "weights": {
                "alpha": self.alpha,
                "beta": self.beta,
                "threshold": self.threshold,
            },
        }
