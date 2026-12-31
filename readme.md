# Loan Approval Prediction

**Problem:** predict Approved / Rejected from applicant and loan attributes.
**User:** loan officer doing first-pass screening. **Success metric:** F0.5 (precision-weighted).
**Dataset:** https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset
(4269 rows, target `loan_status`)

## Run (Python 3.10+)
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## EDA and cleaning summary
- No missing values or duplicates; 28 negative asset values treated as missing and median-imputed.
- Classes: 62.2% Approved, 37.8% Rejected.
- `loan_id` removed. CIBIL score is the strongest predictor.
- Added total assets, loan/income, assets/loan and yearly repayment/income.

## Result
Decision Tree (max depth 5): 100% on 854 test rows. A plain tree without the ratio
features scored about 97-98%. The data appears to follow simple rules (likely synthetic),
so do not expect this on real lending data.

## Screenshots
Add your app screenshots to a `screenshots/` folder.

## Notebook
    pip install notebook matplotlib
    jupyter notebook
Open loan_project.ipynb and choose Run > Run All Cells.