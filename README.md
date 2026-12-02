# AI-Based Financial Fraud Detection System

A reproducible binary-classification project comparing **Logistic Regression** and **Random Forest** on the public ULB/Kaggle European Credit Card Fraud Detection dataset.

## Dataset
Download `creditcard.csv` from [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in `data/creditcard.csv`.
The dataset has 284,807 transactions and 492 fraud cases (about 0.172%). Features are `Time`, `V1`–`V28`, `Amount`; target `Class` (1 = fraud, 0 = genuine). V1–V28 are PCA-transformed/anonymized.

## Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python src/train_model.py --data data/creditcard.csv
python src/predict.py --input data/new_transactions.csv --output reports/scored_transactions.csv
```
Or open `notebooks/Fraud_Detection_Analysis.ipynb` in Jupyter and run all cells.

## Method
- Validates schema and binary target.
- Uses stratified train/validation/test split (70/15/15).
- Fits preprocessing only on training data (median imputation + scaling).
- Compares Logistic Regression and Random Forest with class weighting.
- Selects a decision threshold on validation data by F1; evaluates once on held-out test data.
- Reports precision, recall, F1, ROC-AUC, average precision (PR-AUC/AP), confusion matrix.
- Saves the fitted pipeline, threshold, metrics and plots.

**Important:** Accuracy alone is misleading for this severely imbalanced dataset. Use recall, precision, F1 and average precision alongside the confusion matrix. The saved model is created when training is run against the downloaded real dataset. No real-data model or performance score is fabricated in this starter package.

## Files
- `src/train_model.py` – training, threshold selection, evaluation, exports
- `src/predict.py` – batch scoring CLI
- `notebooks/Fraud_Detection_Analysis.ipynb` – full analysis workflow
- `reports/Project_Report.docx` – project report template and methodology
- `reports/figures/` – reference dataset visualization and workflow illustration

## Web UI
After training the model, launch the dashboard:
```bash
streamlit run app.py
```
The UI supports a dashboard, single-transaction analysis, batch CSV scoring, and CSV export.
