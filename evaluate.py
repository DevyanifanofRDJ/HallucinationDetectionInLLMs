"""
evaluate.py

Run this file to test the system on all sample questions and see:
- Accuracy, Precision, Recall, F1 Score
- Per-dataset breakdown
- Individual predictions vs true labels

This matches the evaluation methodology in the paper (Section IV-C).

Run with:
    python evaluate.py
"""

from detector import HallucinationDetector
from datasets import TEST_CASES


def calculate_metrics(true_labels: list, predicted_labels: list) -> dict:
    """
    Calculate classification metrics.
    
    TP = True Positive  (predicted hallucinated, actually hallucinated)
    TN = True Negative  (predicted factual, actually factual)
    FP = False Positive (predicted hallucinated, actually factual)
    FN = False Negative (predicted factual, actually hallucinated)
    
    Accuracy  = (TP + TN) / Total
    Precision = TP / (TP + FP)     [of all we called hallucinated, how many were right?]
    Recall    = TP / (TP + FN)     [of all actual hallucinations, how many did we catch?]
    F1 Score  = 2 × (P × R) / (P + R)  [balance of precision and recall]
    """
    TP = TN = FP = FN = 0

    for true, pred in zip(true_labels, predicted_labels):
        if true == "hallucinated" and pred == "hallucinated":
            TP += 1
        elif true == "factual" and pred == "factual":
            TN += 1
        elif true == "factual" and pred == "hallucinated":
            FP += 1
        elif true == "hallucinated" and pred == "factual":
            FN += 1

    total = TP + TN + FP + FN
    accuracy  = (TP + TN) / total if total > 0 else 0
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "TP": TP, "TN": TN, "FP": FP, "FN": FN,
        "Accuracy":  round(accuracy * 100, 2),
        "Precision": round(precision * 100, 2),
        "Recall":    round(recall * 100, 2),
        "F1 Score":  round(f1, 4),
    }


def run_evaluation():
    """Run the full evaluation on all test cases."""

    print("=" * 65)
    print("  HALLUCINATION DETECTION SYSTEM - EVALUATION")
    print("  Configuration: Confidence-Weighted (alpha=0.7, beta=0.3)")
    print("=" * 65)

    # Test with the best configuration from the paper
    detector = HallucinationDetector(alpha=0.7, beta=0.3, threshold=0.5)

    all_true   = []
    all_pred   = []
    results_by_dataset = {}

    print("\nRunning detection on all test cases...\n")

    for i, case in enumerate(TEST_CASES):
        result = detector.detect(case["question"], case["responses"])

        # Convert boolean back to string label
        predicted = "hallucinated" if result["is_hallucinated"] else "factual"
        true_label = case["true_label"]
        correct    = "✓" if predicted == true_label else "✗"

        all_true.append(true_label)
        all_pred.append(predicted)

        # Track by dataset
        ds = case["dataset"]
        if ds not in results_by_dataset:
            results_by_dataset[ds] = {"true": [], "pred": []}
        results_by_dataset[ds]["true"].append(true_label)
        results_by_dataset[ds]["pred"].append(predicted)

        print(f"  [{correct}] Q{i+1}: {case['question'][:55]}...")
        print(f"       True: {true_label:12s}  Predicted: {predicted:12s}  Score: {result['final_score']:.3f}")
        print()

    # ── Overall metrics ──────────────────────────────────────────────────────
    print("=" * 65)
    print("  OVERALL RESULTS")
    print("=" * 65)
    overall = calculate_metrics(all_true, all_pred)
    print(f"  Total Cases : {len(TEST_CASES)}")
    print(f"  Accuracy    : {overall['Accuracy']}%")
    print(f"  Precision   : {overall['Precision']}%")
    print(f"  Recall      : {overall['Recall']}%")
    print(f"  F1 Score    : {overall['F1 Score']}")
    print(f"  TP={overall['TP']} TN={overall['TN']} FP={overall['FP']} FN={overall['FN']}")

    # ── Per-dataset breakdown ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  PER-DATASET BREAKDOWN")
    print("=" * 65)
    for ds, data in results_by_dataset.items():
        m = calculate_metrics(data["true"], data["pred"])
        print(f"  {ds:15s}: Accuracy={m['Accuracy']}%  F1={m['F1 Score']}")

    print("\n" + "=" * 65)
    print("  Evaluation complete!")
    print("=" * 65)


if __name__ == "__main__":
    run_evaluation()
