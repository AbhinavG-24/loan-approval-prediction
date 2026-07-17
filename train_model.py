"""
train_model.py
Loads the real loan dataset, preprocesses it, trains & compares models,
and saves the best pipeline.
Run: python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)

DATA_PATH = "data/loan_data.csv"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

TARGET_COL = "Loan_Approval_Status"
ID_COL = "Applicant_ID"

CATEGORICAL_COLS = [
    "Gender", "Marital_Status", "Education", "Employment_Status",
    "Occupation_Type", "Residential_Status", "City/Town",
    "Loan_Purpose", "Loan_Type", "Co-Applicant",
]

NUMERIC_COLS = [
    "Age", "Dependents", "Annual_Income", "Monthly_Expenses", "Credit_Score",
    "Existing_Loans", "Total_Existing_Loan_Amount", "Outstanding_Debt",
    "Loan_History", "Loan_Amount_Requested", "Loan_Term", "Interest_Rate",
    "Bank_Account_History", "Transaction_Frequency", "Default_Risk",
]


def load_and_clean(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[ID_COL])

    # Impute missing values defensively, even though this dataset is clean
    for col in CATEGORICAL_COLS:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in NUMERIC_COLS:
        df[col] = df[col].fillna(df[col].median())

    # Feature engineering — ratios that map to how real underwriting works.
    # These are computed the SAME way here as they will be at inference time
    # in app.py, so the model learns a consistent, correctly-signed relationship.
    df["DTI"] = df["Loan_Amount_Requested"] / (df["Annual_Income"] + 1)
    df["DebtBurdenRatio"] = (df["Outstanding_Debt"] + df["Total_Existing_Loan_Amount"]) / (df["Annual_Income"] + 1)
    df["NetAnnualIncome"] = df["Annual_Income"] - (df["Monthly_Expenses"] * 12)

    return df


ENGINEERED_COLS = ["DTI", "DebtBurdenRatio", "NetAnnualIncome"]


def encode_features(df, encoders=None, fit=True):
    df = df.copy()
    if fit:
        encoders = {}
        for col in CATEGORICAL_COLS:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    else:
        for col in CATEGORICAL_COLS:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])
    return df, encoders


def main():
    df = load_and_clean(DATA_PATH)

    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])

    X_encoded, encoders = encode_features(X, fit=True)

    feature_cols = list(X_encoded.columns)
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_depth=10, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42
        ),
    }

    results = {}
    fitted_models = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        proba = model.predict_proba(X_test_scaled)[:, 1]

        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
            "f1": f1_score(y_test, preds),
            "roc_auc": roc_auc_score(y_test, proba),
        }
        fitted_models[name] = model
        print(f"\n{name}")
        print(json.dumps(results[name], indent=2))
        print(confusion_matrix(y_test, preds))

    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = fitted_models[best_name]
    print(f"\nBest model: {best_name} (ROC-AUC={results[best_name]['roc_auc']:.3f})")

    if hasattr(best_model, "feature_importances_"):
        importances = dict(zip(feature_cols, best_model.feature_importances_.tolist()))
    else:
        importances = dict(zip(feature_cols, np.abs(best_model.coef_[0]).tolist()))

    # Sanity check: print sign/direction of key risk features so we catch
    # backwards relationships before shipping the model.
    if hasattr(best_model, "coef_"):
        print("\nLogisticRegression coefficients (sign check):")
        for f, c in zip(feature_cols, best_model.coef_[0]):
            print(f"  {f:25s} {c:+.4f}")

    joblib.dump(best_model, f"{MODEL_DIR}/loan_model.pkl")
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")
    joblib.dump(encoders, f"{MODEL_DIR}/encoders.pkl")

    metadata = {
        "best_model": best_name,
        "feature_cols": feature_cols,
        "metrics": results,
        "feature_importance": importances,
        "sklearn_version": __import__("sklearn").__version__,
    }
    with open(f"{MODEL_DIR}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSaved model, scaler, encoders, and metadata to /model")


if __name__ == "__main__":
    main()
