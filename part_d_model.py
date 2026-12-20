import json
import os

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
           "tickets_90d", "avg_resolution_hours", "high_priority_tickets",
           "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL


def load_data():
    df = pd.read_csv("outputs/subscriber_features.csv")          # file order, no sorting
    df["tickets_90d"] = df["tickets_90d"].fillna(0)               # empty count = no ticket
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    return df


def encode(df):
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)
    return X, df["churned"]


def make_lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, random_state=SEED))


# ---------- Task 1: split and baseline ----------
def split_and_baseline(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    lazy = np.zeros(len(y_test), dtype=int)                       # "nobody churns"
    out = {"train_rows": len(X_train), "test_rows": len(X_test),
           "train_churners": int(y_train.sum()), "test_churners": int(y_test.sum()),
           "lazy_accuracy": round(float(accuracy_score(y_test, lazy)), 4),
           "lazy_recall": float(recall_score(y_test, lazy, zero_division=0))}
    with open("outputs/split_and_baseline.json", "w") as f:
        json.dump(out, f, indent=2)
    print(out)
    return X_train, X_test, y_train, y_test


# ---------- Task 2: leakage hunt ----------
def leakage_scan(df):
    cols = {c: df[c] for c in NUMERIC}
    cols["avg_resolution_hours"] = df["avg_resolution_hours"].fillna(df["avg_resolution_hours"].median())
    cols["retention_offer_declined"] = df["retention_offer_declined"]
    cols["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)   # "is not empty"
    rows = []
    for name, values in cols.items():
        a = roc_auc_score(df["churned"], values)
        auc = max(a, 1 - a)                                        # direction-free
        rows.append((name, round(float(auc), 4), bool(auc >= 0.90)))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        "outputs/leakage_scan.csv", index=False)
    print(pd.DataFrame(rows, columns=["feature", "auc", "flagged"]).to_string())


def leakage_model_comparison(df, X, X_train, X_test, y_train, y_test):
    X_leak = X.copy()
    X_leak["retention_offer_declined"] = df["retention_offer_declined"].astype(float)
    X_leak["cancellation_reason_given"] = df["cancellation_reason"].notna().astype(float)
    rows = []
    for variant, features in [("clean", X), ("with_leaks", X_leak)]:
        Xtr, Xte = features.loc[X_train.index], features.loc[X_test.index]
        model = make_lr().fit(Xtr, y_train)
        auc = roc_auc_score(y_test, model.predict_proba(Xte)[:, 1])
        coefs = pd.Series(model[-1].coef_[0], index=features.columns).abs().sort_values(ascending=False)
        largest = coefs.iloc[0]
        others = coefs.iloc[1:].median()                           # median of all the other features
        rows.append((variant, round(float(auc), 4), round(float(largest), 4), round(float(others), 4)))
    out = pd.DataFrame(rows, columns=["variant", "test_auc", "largest_abs_coefficient",
                                      "median_abs_other_coefficients"])
    out.to_csv("outputs/leakage_model_comparison.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    df = load_data()
    X, y = encode(df)
    print("feature columns:", X.shape[1])                          # expect 12
    X_train, X_test, y_train, y_test = split_and_baseline(X, y)
    leakage_scan(df)
    leakage_model_comparison(df, X, X_train, X_test, y_train, y_test)