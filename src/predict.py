"""Score new transactions using the trained model artifact."""
from pathlib import Path
import argparse
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="CSV of transactions; omit Class")
    p.add_argument("--output", default=str(ROOT/"reports"/"scored_transactions.csv"))
    p.add_argument("--model", default=str(ROOT/"models"/"fraud_detection_model.joblib"))
    args = p.parse_args()
    artifact = joblib.load(args.model)
    df = pd.read_csv(args.input)
    expected = artifact["feature_columns"]
    missing = sorted(set(expected)-set(df.columns))
    extra = sorted(set(df.columns)-set(expected))
    if missing or extra:
        raise ValueError(f"Feature schema mismatch. Missing={missing}; unexpected={extra}")
    df = df[expected]
    prob = artifact["pipeline"].predict_proba(df)[:, 1]
    scored = df.copy()
    scored["fraud_probability"] = prob
    scored["prediction"] = (prob >= artifact["threshold"]).astype(int)
    scored["prediction_label"] = scored["prediction"].map({0:"Legitimate", 1:"Fraud"})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored)} transactions -> {args.output}")

if __name__ == "__main__":
    main()
