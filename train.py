import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector as selector
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             fbeta_score, make_scorer, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from features import CATEGORICAL, add_features, clean

SEED = 42
OUT = Path("reports")
OUT.mkdir(exist_ok=True)


def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=120)
    plt.close()


# 1. Load and inspect
raw = pd.read_csv("data/loan_approval_dataset.csv")
raw.columns = raw.columns.str.strip()
print("Shape:", raw.shape)
print(raw.dtypes, raw.describe().T, sep="\n")
print("Missing values:", int(raw.isna().sum().sum()))

# 2. Clean
df = clean(raw)
duplicates = int(df.drop(columns="loan_id").duplicated().sum())
negatives = int((raw.select_dtypes("number") < 0).sum().sum())
df = df.drop(columns="loan_id").drop_duplicates()   # identifier is irrelevant
df = df.dropna(subset=["loan_status"])
print(f"Duplicates: {duplicates}, negative values: {negatives}")
print(df["loan_status"].value_counts(normalize=True))

# 3. EDA plots
df["loan_status"].value_counts().plot.bar(title="Target class balance", rot=0)
save_plot("class_balance.png")
df.hist(figsize=(12, 9), bins=30)
save_plot("distributions.png")
corr = df.assign(approved=(df.loan_status == "Approved").astype(int)).corr(numeric_only=True)
plt.figure(figsize=(10, 8))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar()
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
save_plot("correlations.png")

# 4. Stratified split BEFORE fitting any preprocessing
X = df.drop(columns="loan_status")
y = (df["loan_status"] == "Approved").astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

# 5. Preprocessing, inside the pipeline
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]),
     selector(dtype_include="number")),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore", drop="if_binary"))]),
     CATEGORICAL),
])

models = {
    "Baseline (majority class)": (DummyClassifier(strategy="most_frequent"), {}),
    "Logistic Regression": (LogisticRegression(max_iter=2000),
                            {"model__C": [0.1, 1, 10]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"model__max_depth": [3, 5, 7, 10, None],
                       "model__min_samples_leaf": [1, 5, 10]}),
    "SVM": (SVC(), {"model__kernel": ["linear", "rbf"], "model__C": [0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(), {"model__n_neighbors": [3, 5, 7, 11, 15, 21]}),
}

# F0.5 weights precision more: approving a risky loan is the costlier mistake
scorer = make_scorer(fbeta_score, beta=0.5, zero_division=0)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

rows, fitted = [], {}
for name, (model, grid) in models.items():
    pipe = Pipeline([("features", FunctionTransformer(add_features)),
                     ("preprocess", preprocess),
                     ("model", model)])
    search = GridSearchCV(pipe, grid, scoring=scorer, cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    best = fitted[name] = search.best_estimator_
    pred = best.predict(X_test)
    train_pred = best.predict(X_train)
    rows.append({
        "Model": name,
        "CV F0.5": search.best_score_,
        "Train accuracy": accuracy_score(y_train, train_pred),
        "Test accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "Best settings": str(search.best_params_).replace("model__", ""),
    })
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Rejected", "Approved"], cmap="Greens")
    plt.title(name)
    save_plot(f"cm_{name.split()[0].lower()}.png")

# 6. Compare, and select using cross-validation only (test set stays unbiased)
results = pd.DataFrame(rows).round(4)
results.to_csv(OUT / "model_comparison.csv", index=False)
print(results.to_string(index=False))
best_name = results.loc[results["CV F0.5"].idxmax(), "Model"]
best = fitted[best_name]

# 7. Misclassified applications
pred = best.predict(X_test)
wrong = X_test.assign(actual=y_test, predicted=pred)[pred != y_test]
wrong.to_csv(OUT / "misclassified.csv", index=False)

# 8. Decision tree feature importance
tree = fitted["Decision Tree"]
names = tree.named_steps["preprocess"].get_feature_names_out()
imp = pd.Series(tree.named_steps["model"].feature_importances_,
                index=[n.split("__")[1] for n in names]).sort_values()
imp.plot.barh(title="Decision tree feature importance")
save_plot("feature_importance.png")

# 9. Save the complete pipeline
joblib.dump(best, "loan_pipeline.joblib")
(OUT / "summary.json").write_text(json.dumps(
    {"best_model": best_name, "test_errors": len(wrong), "test_size": len(y_test)}))
print(f"\nBest model: {best_name} ({len(wrong)}/{len(y_test)} test errors)")
print(imp.sort_values(ascending=False).head(5))
