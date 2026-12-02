"""Train and compare Logistic Regression and Random Forest fraud classifiers."""
from pathlib import Path
import argparse, json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_recall_curve, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay, RocCurveDisplay,
    PrecisionRecallDisplay)

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Class"

def load_data(path):
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError("Expected target column 'Class' (1=fraud, 0=legitimate).")
    if not set(df[TARGET].dropna().unique()).issubset({0, 1}):
        raise ValueError("'Class' must contain only 0 and 1.")
    df = df.dropna(subset=[TARGET]).drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].astype(int)
    non_numeric = X.select_dtypes(exclude=np.number).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns are not supported: {non_numeric}")
    return X, y

def build_models(features):
    prep = ColumnTransformer([
        ("numeric", Pipeline([("imputer", SimpleImputer(strategy="median")),
                              ("scaler", StandardScaler())]), features)
    ], remainder="drop")
    return {
        "Logistic Regression": Pipeline([
            ("prep", prep),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000,
                                          solver="liblinear", random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("prep", prep),
            ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                class_weight="balanced_subsample", n_jobs=-1, random_state=42))
        ])
    }

def best_f1_threshold(y_true, probabilities):
    p, r, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2*p[:-1]*r[:-1] / (p[:-1]+r[:-1]+1e-12)
    return float(thresholds[int(np.nanargmax(f1))])

def metrics(y, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "average_precision": float(average_precision_score(y, proba)),
        "confusion_matrix": confusion_matrix(y, pred).tolist()
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT/"data"/"creditcard.csv"))
    args = parser.parse_args()
    out = ROOT/"reports"; figs = out/"figures"; models_dir = ROOT/"models"
    figs.mkdir(parents=True, exist_ok=True); models_dir.mkdir(exist_ok=True)
    X, y = load_data(args.data)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)

    results, fitted = {}, {}
    for name, model in build_models(X.columns.tolist()).items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        threshold = best_f1_threshold(y_val, val_proba)
        test_proba = model.predict_proba(X_test)[:, 1]
        results[name] = metrics(y_test, test_proba, threshold)
        fitted[name] = (model, threshold, test_proba)

    # Select using validation-derived threshold and validation AP, never test metrics.
    val_ap = {}
    for name, (model, threshold, _) in fitted.items():
        val_ap[name] = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
    best_name = max(val_ap, key=val_ap.get)
    best_model, best_threshold, best_test_proba = fitted[best_name]
    joblib.dump({"pipeline": best_model, "threshold": best_threshold,
                 "feature_columns": X.columns.tolist(), "model_name": best_name},
                models_dir/"fraud_detection_model.joblib")

    pd.DataFrame(results).T.to_csv(out/"model_comparison.csv")
    (models_dir/"model_metadata.json").write_text(json.dumps({
        "selected_model": best_name, "selection_metric": "validation average precision",
        "validation_average_precision": val_ap, "test_metrics": results,
        "threshold_selected_on_validation": best_threshold,
        "dataset_rows_after_cleaning": len(X), "class_counts": y.value_counts().to_dict()
    }, indent=2), encoding="utf-8")

    # Model comparison plot
    names = list(results)
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(names)); width = 0.24
    for i, key in enumerate(["precision", "recall", "f1"]):
        ax.bar(x+(i-1)*width, [results[n][key] for n in names], width, label=key.title())
    ax.set_xticks(x, names); ax.set_ylim(0, 1.05); ax.set_ylabel("Score")
    ax.set_title("Held-out test performance (threshold selected on validation)")
    ax.legend(); fig.tight_layout(); fig.savefig(figs/"model_comparison.png", dpi=160); plt.close(fig)

    # Confusion matrix and curves for selected model
    pred = (best_test_proba >= best_threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Legitimate", "Fraud"], ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix – {best_name}"); fig.tight_layout()
    fig.savefig(figs/"confusion_matrix.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, best_test_proba, ax=ax, name=best_name)
    ax.set_title("ROC curve – held-out test set"); fig.tight_layout()
    fig.savefig(figs/"roc_curve.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, best_test_proba, ax=ax, name=best_name)
    ax.set_title("Precision–Recall curve – held-out test set"); fig.tight_layout()
    fig.savefig(figs/"precision_recall_curve.png", dpi=160); plt.close(fig)

    print("Selected:", best_name)
    print(json.dumps(results, indent=2))
    print("Saved model to", models_dir/"fraud_detection_model.joblib")

if __name__ == "__main__":
    main()
