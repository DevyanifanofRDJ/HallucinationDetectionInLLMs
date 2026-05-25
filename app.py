"""
app.py

Streamlit web dashboard for the Hallucination Detection System.
This creates an interactive UI where you can:
- Enter a question and multiple responses
- Adjust alpha/beta weights with sliders
- See real-time detection results with score breakdown

Run with:
    streamlit run app.py
"""

import streamlit as st
from detector import HallucinationDetector
from datasets import TEST_CASES

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hallucination Detector",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Hallucination Detection in LLMs")
st.markdown(
    """
    **Final Year Project** — ABES Engineering College, Ghaziabad  
    Combines *confidence scoring* + *retrieval-augmented verification* to detect AI hallucinations.
    """
)

# ── Sidebar controls ──────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Configuration")

alpha = st.sidebar.slider(
    "Alpha (Confidence weight)",
    min_value=0.0, max_value=1.0, value=0.7, step=0.1,
    help="How much to trust the self-consistency confidence score"
)

beta = st.sidebar.slider(
    "Beta (RAG weight)",
    min_value=0.0, max_value=1.0, value=0.3, step=0.1,
    help="How much to trust the knowledge base verification score"
)

threshold = st.sidebar.slider(
    "Decision Threshold",
    min_value=0.0, max_value=1.0, value=0.5, step=0.05,
    help="Scores above this = factual. Scores below = hallucinated."
)

st.sidebar.info(f"**Formula:** Final = {alpha}×Conf + {beta}×RAG")

# ── Main tabs ─────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔎 Custom Detection", "📊 Evaluate on Dataset", "📖 How It Works"])

# ─── Tab 1: Custom Detection ──────────────────────────────────────────────────
with tab1:
    st.subheader("Test Custom Responses")
    st.markdown("Enter a question and up to 5 responses (simulate what an LLM might say)")

    question = st.text_input(
        "Question",
        value="Who was the first person to walk on the Moon?"
    )

    col1, col2 = st.columns(2)
    with col1:
        r1 = st.text_area("Response 1", value="Neil Armstrong walked on the Moon in 1969.", height=80)
        r2 = st.text_area("Response 2", value="Neil Armstrong, Apollo 11 mission.", height=80)
        r3 = st.text_area("Response 3", value="Neil Armstrong on July 20, 1969.", height=80)
    with col2:
        r4 = st.text_area("Response 4", value="Neil Armstrong was the first human on the Moon.", height=80)
        r5 = st.text_area("Response 5", value="Neil Armstrong, 1969.", height=80)

    if st.button("🚀 Detect Hallucination", type="primary"):
        responses = [r for r in [r1, r2, r3, r4, r5] if r.strip()]

        if len(responses) < 2:
            st.warning("Please enter at least 2 responses.")
        else:
            with st.spinner("Analyzing..."):
                detector = HallucinationDetector(alpha=alpha, beta=beta, threshold=threshold)
                result = detector.detect(question, responses)

            # Display verdict
            if result["is_hallucinated"]:
                st.error(f"## ⚠️ HALLUCINATED  (Score: {result['final_score']})")
            else:
                st.success(f"## ✅ FACTUAL  (Score: {result['final_score']})")

            st.markdown(f"**Explanation:** {result['explanation']}")

            # Score breakdown
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.metric(
                    "Confidence Score",
                    f"{result['confidence_scores']['combined_confidence']:.3f}",
                    help="Self-consistency + entropy"
                )
            with col_b:
                st.metric(
                    "RAG Score",
                    f"{result['rag_result']['rag_score']:.3f}",
                    help="Knowledge base similarity"
                )
            with col_c:
                st.metric(
                    "Final Score",
                    f"{result['final_score']:.3f}",
                    delta=f"threshold: {threshold}",
                )

            # Top matching facts
            if result["rag_result"]["top_facts"]:
                st.subheader("📚 Most Relevant Facts from Knowledge Base")
                for i, (fact, score) in enumerate(zip(
                    result["rag_result"]["top_facts"],
                    result["rag_result"]["similarity_scores"]
                )):
                    st.markdown(f"**{i+1}.** {fact} *(similarity: {score})*")

# ─── Tab 2: Evaluate on Dataset ───────────────────────────────────────────────
with tab2:
    st.subheader("Evaluate on Sample Dataset")
    st.markdown(f"Running on {len(TEST_CASES)} test cases from TruthfulQA, HotpotQA, and FEVER")

    dataset_filter = st.selectbox(
        "Filter by dataset",
        ["All", "TruthfulQA", "HotpotQA", "FEVER"]
    )

    if st.button("▶️ Run Evaluation", type="primary"):
        cases = TEST_CASES if dataset_filter == "All" else [
            c for c in TEST_CASES if c["dataset"] == dataset_filter
        ]

        detector = HallucinationDetector(alpha=alpha, beta=beta, threshold=threshold)

        all_true, all_pred = [], []
        rows = []

        with st.spinner(f"Evaluating {len(cases)} cases..."):
            for case in cases:
                result = detector.detect(case["question"], case["responses"])
                predicted = "hallucinated" if result["is_hallucinated"] else "factual"
                correct = predicted == case["true_label"]

                all_true.append(case["true_label"])
                all_pred.append(predicted)
                rows.append({
                    "✓": "✅" if correct else "❌",
                    "Dataset": case["dataset"],
                    "Question": case["question"][:60] + "...",
                    "True": case["true_label"],
                    "Predicted": predicted,
                    "Score": result["final_score"],
                })

        # Metrics
        TP = sum(1 for t, p in zip(all_true, all_pred) if t == "hallucinated" and p == "hallucinated")
        TN = sum(1 for t, p in zip(all_true, all_pred) if t == "factual" and p == "factual")
        FP = sum(1 for t, p in zip(all_true, all_pred) if t == "factual" and p == "hallucinated")
        FN = sum(1 for t, p in zip(all_true, all_pred) if t == "hallucinated" and p == "factual")
        n = len(all_true)

        accuracy  = (TP + TN) / n
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall    = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1        = 2*precision*recall / (precision+recall) if (precision+recall) > 0 else 0

        # Display metrics
        st.subheader("📊 Results")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy",  f"{accuracy*100:.1f}%")
        m2.metric("Precision", f"{precision*100:.1f}%")
        m3.metric("Recall",    f"{recall*100:.1f}%")
        m4.metric("F1 Score",  f"{f1:.4f}")

        # Results table
        st.subheader("Individual Predictions")
        st.dataframe(rows, use_container_width=True)

# ─── Tab 3: How It Works ──────────────────────────────────────────────────────
with tab3:
    st.subheader("📖 How the System Works")

    st.markdown("""
    ### System Architecture

    The hallucination detection pipeline has **4 main steps**:

    ---
    
    #### Step 1: Multiple Response Generation
    Ask the LLM the **same question N times** (default N=5).
    - If the LLM knows the answer → responses will be consistent
    - If the LLM is hallucinating → responses will vary widely

    ---

    #### Step 2: Confidence Scoring
    We measure consistency using two methods:

    **Self-Consistency Score:**
    > Convert each response to a vector using a sentence embedding model.  
    > Calculate cosine similarity between all pairs.  
    > `Similarity(A, B) = (A · B) / (|A| × |B|)`  
    > Average similarity → confidence score

    **Entropy-Based Score:**
    > Measures how "spread out" the responses are.  
    > `H = -Σ p(x) log p(x)`  
    > High entropy = uncertain = likely hallucinating

    ---

    #### Step 3: RAG Verification
    Compare the response against a **knowledge base** using FAISS:
    > Convert knowledge base facts to vectors → build FAISS index  
    > Convert response to vector → search for nearest neighbors  
    > Similarity to closest fact → RAG score

    ---

    #### Step 4: Final Decision
    Combine both scores:
    > `Final = α × Confidence + β × RAG`  
    > Best config: α=0.7, β=0.3  
    > If Final > 0.5 → **FACTUAL** ✅  
    > If Final ≤ 0.5 → **HALLUCINATED** ⚠️
    """)

    st.info(
        "**Paper Result:** Confidence-Weighted system achieves F1=0.7522 with 100% recall "
        "on TruthfulQA, HotpotQA, and FEVER benchmarks."
    )
