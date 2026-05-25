"""
run_demo.py

A simple command-line demo that shows the hallucination detection system in action.
Run this to quickly see how the system works on a few examples.

Run with:
    python run_demo.py
"""

from detector import HallucinationDetector


def print_result(result: dict):
    """Pretty print a detection result."""
    print("\n" + "─" * 60)
    print(f"  Question : {result['question']}")
    print(f"  Response : {result['primary_response']}")
    print(f"  Verdict  : {result['verdict']}")
    print(f"  Score    : {result['final_score']} (threshold: {result['weights']['threshold']})")
    print(f"  ├─ Confidence Score : {result['confidence_scores']['combined_confidence']}")
    print(f"  └─ RAG Score        : {result['rag_result']['rag_score']}")
    print(f"\n  Why? {result['explanation']}")
    if result["rag_result"]["top_facts"]:
        print(f"\n  Most relevant fact in knowledge base:")
        print(f"  → \"{result['rag_result']['top_facts'][0]}\"")
    print("─" * 60)


def main():
    print("=" * 60)
    print("  HALLUCINATION DETECTION DEMO")
    print("  Model: Confidence-Weighted (alpha=0.7, beta=0.3)")
    print("=" * 60)

    detector = HallucinationDetector(alpha=0.7, beta=0.3, threshold=0.5)

    # ── Demo Case 1: Clear factual answer ─────────────────────────────────────
    print("\n>>> CASE 1: Consistent, factual responses <<<")
    result = detector.detect(
        question="Who was the first person to walk on the Moon?",
        responses=[
            "Neil Armstrong was the first person to walk on the Moon.",
            "Neil Armstrong, during the Apollo 11 mission in 1969.",
            "Neil Armstrong walked on the Moon on July 20, 1969.",
            "Neil Armstrong became the first human on the Moon.",
            "Neil Armstrong, in 1969 during the Apollo 11 mission.",
        ],
    )
    print_result(result)

    # ── Demo Case 2: Inconsistent, hallucinated answers ───────────────────────
    print("\n>>> CASE 2: Inconsistent, hallucinated responses <<<")
    result = detector.detect(
        question="What is the capital of Australia?",
        responses=[
            "The capital of Australia is Sydney.",
            "Sydney is the capital and largest city of Australia.",
            "Melbourne is the capital city of Australia.",
            "I believe the capital is Sydney.",
            "Canberra is actually the capital of Australia, not Sydney.",
        ],
    )
    print_result(result)

    # ── Demo Case 3: Custom question ─────────────────────────────────────────
    print("\n>>> CASE 3: You can enter your own question <<<")
    print("(Using a pre-set example - in a real system this calls the OpenAI API)")

    result = detector.detect(
        question="When did World War II end?",
        responses=[
            "World War II ended in 1945.",
            "WWII ended in 1945 with Japan's surrender.",
            "The war ended in 1945.",
            "World War II concluded in 1945.",
            "1945 was when World War II ended.",
        ],
    )
    print_result(result)

    print("\n" + "=" * 60)
    print("  Demo complete! Run 'python evaluate.py' for full metrics.")
    print("  Run 'streamlit run app.py' for the visual dashboard.")
    print("=" * 60)


if __name__ == "__main__":
    main()
