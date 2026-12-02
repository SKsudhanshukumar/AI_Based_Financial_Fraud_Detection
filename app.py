"""Streamlit UI for the AI-Based Financial Fraud Detection System."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fraud_detection_model.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="AI Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ AI-Based Financial Fraud Detection")
st.caption("Machine-learning decision support for identifying potentially fraudulent card transactions.")

with st.sidebar:
    st.header("Navigation")
    page = st.radio("Choose a page", ["Dashboard", "Single transaction", "Batch analysis", "About"])
    st.divider()
    st.caption("Model: Logistic Regression / Random Forest")
    st.caption("Upload transaction data or train the model first.")

def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

artifact = load_artifact()

if page == "Dashboard":
    st.subheader("Overview")
    if META_PATH.exists():
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        metrics = meta.get("test_metrics", {}).get(meta.get("selected_model"), {})
        a, b, c, d = st.columns(4)
        a.metric("Selected model", meta.get("selected_model", "—"))
        b.metric("Precision", f"{metrics.get('precision', 0):.3f}" if metrics else "Run training")
        c.metric("Recall", f"{metrics.get('recall', 0):.3f}" if metrics else "Run training")
        d.metric("F1-score", f"{metrics.get('f1', 0):.3f}" if metrics else "Run training")
        st.info("Metrics shown are from the held-out test set produced by the training script.")
    else:
        st.warning("No training results found yet. Download the dataset, place it at data/creditcard.csv, then run `python src/train_model.py`.")
    if artifact:
        st.success(f"Trained model loaded: {artifact.get('model_name', 'Fraud model')}")
        st.write(f"Decision threshold: **{artifact['threshold']:.4f}**")
        st.write(f"Expected input features: **{len(artifact['feature_columns'])}**")
    else:
        st.error("Trained model file is missing: models/fraud_detection_model.joblib")
    st.subheader("How the system works")
    cols = st.columns(5)
    for col, label in zip(cols, ["Upload data", "Preprocess", "Predict risk", "Review alerts", "Export results"]):
        col.markdown(f"**{label}**")

elif page == "Single transaction":
    st.subheader("Check one transaction")
    if not artifact:
        st.warning("Train the model first to enable predictions.")
    else:
        st.write("Enter every feature expected by the trained model. For the standard dataset these are Time, V1–V28 and Amount.")
        with st.form("single_tx"):
            values = {}
            cols = st.columns(3)
            for i, feature in enumerate(artifact["feature_columns"]):
                values[feature] = cols[i % 3].number_input(feature, value=0.0, format="%.6f")
            submitted = st.form_submit_button("Analyze transaction", type="primary")
        if submitted:
            row = pd.DataFrame([values], columns=artifact["feature_columns"])
            probability = float(artifact["pipeline"].predict_proba(row)[0, 1])
            is_fraud = probability >= artifact["threshold"]
            x, y = st.columns(2)
            x.metric("Fraud probability", f"{probability:.2%}")
            y.metric("Model decision", "Potential fraud" if is_fraud else "Likely legitimate")
            if is_fraud:
                st.error("⚠️ Flag for further review. This prediction is not proof of fraud.")
            else:
                st.success("No fraud alert at the current decision threshold.")
            st.progress(min(max(probability, 0.0), 1.0))

elif page == "Batch analysis":
    st.subheader("Upload transactions for batch scoring")
    if not artifact:
        st.warning("Train the model first to enable batch scoring.")
    else:
        st.write("Upload a CSV containing the model's input columns. Do not include the target `Class` column.")
        uploaded = st.file_uploader("Choose transaction CSV", type=["csv"])
        if uploaded:
            data = pd.read_csv(uploaded)
            expected = artifact["feature_columns"]
            missing = sorted(set(expected) - set(data.columns))
            extra = sorted(set(data.columns) - set(expected) - {"Class"})
            if missing or extra:
                st.error(f"Input schema mismatch. Missing columns: {missing or 'None'}. Unexpected columns: {extra or 'None'}.")
            else:
                scored_input = data[expected]
                probabilities = artifact["pipeline"].predict_proba(scored_input)[:, 1]
                scored = data.copy()
                scored["fraud_probability"] = probabilities
                scored["prediction"] = (probabilities >= artifact["threshold"]).astype(int)
                scored["prediction_label"] = scored["prediction"].map({0: "Likely legitimate", 1: "Potential fraud"})
                fraud_count = int(scored["prediction"].sum())
                a, b, c = st.columns(3)
                a.metric("Transactions", len(scored))
                b.metric("Flagged for review", fraud_count)
                c.metric("Flag rate", f"{fraud_count / max(len(scored), 1):.2%}")
                st.dataframe(scored, use_container_width=True)
                st.download_button("Download scored CSV", scored.to_csv(index=False).encode("utf-8"),
                                   file_name="scored_transactions.csv", mime="text/csv")
                fig, ax = plt.subplots()
                ax.hist(probabilities, bins=30)
                ax.set_xlabel("Predicted fraud probability")
                ax.set_ylabel("Transaction count")
                ax.set_title("Predicted risk distribution")
                st.pyplot(fig)
                plt.close(fig)

else:
    st.subheader("About this project")
    st.markdown("""
    This academic prototype compares **Logistic Regression** and **Random Forest** on the public ULB European Credit Card Fraud Detection dataset.

    - `Class = 1` means fraud; `Class = 0` means legitimate in the source dataset.
    - Predictions are risk indicators and should be reviewed by a person.
    - Accuracy can be misleading because the benchmark is highly imbalanced.
    - Do not use this prototype as the sole basis for blocking payments or accusing customers.
    """)
    st.markdown("**Start the app:** `streamlit run app.py`")
