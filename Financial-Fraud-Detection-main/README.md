# AI-Driven Financial Fraud Detection Using Machine Learning – A Practical Implementation

College project notebook based on the IEEE Access review paper:
**“AI-Driven Fraud Detection Models in Financial Networks: A Comprehensive Systematic Review”**.

## What’s in this repo
- `fraud_detection.ipynb` — end-to-end CPU notebook (data loading → preprocessing → 4 models → evaluation → summary → explainability → discussion)
- `requirements.txt` — minimal Python dependencies
- `data/README_DATASET.md` — where to put `creditcard.csv`

## Dataset
Download `creditcard.csv` from Kaggle:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place it at either:
- `creditcard.csv` (project root), or
- `data/creditcard.csv`

## Setup (Windows PowerShell)
Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
Open the notebook in VS Code (Notebook UI) or Jupyter:

```powershell
jupyter lab
```python -m venv .venv

Then open `fraud_detection.ipynb` and run cells top-to-bottom.

## Notes
- Runs on CPU only.
- Uses `class_weight` / `sample_weight` to handle imbalance (no SMOTE).
- Uses fraud-detection-appropriate metrics (PR-AUC, FPR, confusion matrix), not accuracy alone.
