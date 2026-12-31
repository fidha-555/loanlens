"""Shared by train.py and app.py (the saved pipeline imports this file)."""
import numpy as np
import pandas as pd

ASSETS = ["residential_assets_value", "commercial_assets_value",
          "luxury_assets_value", "bank_asset_value"]
CATEGORICAL = ["education", "self_employed"]


def clean(df):
    """Rule-based cleaning. Learns nothing from the data, so it cannot leak."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    for col in df.select_dtypes(exclude="number"):
        df[col] = df[col].str.strip()
    # Negative asset values are invalid: mark missing, the pipeline imputes them
    df[ASSETS] = df[ASSETS].mask(df[ASSETS] < 0, np.nan)
    return df


def add_features(X):
    X = X.copy()
    income = X["income_annum"].replace(0, np.nan)
    X["total_assets"] = X[ASSETS].sum(axis=1, min_count=1)
    X["loan_to_income"] = X["loan_amount"] / income
    X["assets_to_loan"] = X["total_assets"] / X["loan_amount"].replace(0, np.nan)
    X["yearly_repayment_to_income"] = X["loan_amount"] / X["loan_term"] / income
    return X
