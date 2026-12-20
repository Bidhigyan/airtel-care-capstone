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

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_val_predict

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

# ---------- Task 3: compare 16 model families ----------
def model_zoo():
    return {
        "lr": LogisticRegression(max_iter=1000, random_state=SEED),
        "knn_k3": KNeighborsClassifier(n_neighbors=3),
        "knn_k5": KNeighborsClassifier(n_neighbors=5),
        "knn_k7": KNeighborsClassifier(n_neighbors=7),
        "knn_k9": KNeighborsClassifier(n_neighbors=9),
        "knn_k11": KNeighborsClassifier(n_neighbors=11),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=SEED),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=SEED),
        "dt_entropy_d4": DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=SEED),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=SEED),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=SEED),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=SEED),
        "gb_lr0.1": GradientBoostingClassifier(learning_rate=0.1, max_depth=3,
                                               n_estimators=100, random_state=SEED),
        "gb_lr0.5": GradientBoostingClassifier(learning_rate=0.5, max_depth=3,
                                               n_estimators=100, random_state=SEED),
    }


def model_comparison(X_train, y_train):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in model_zoo().items():
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)
        r = cross_validate(pipe, X_train, y_train, cv=cv,
                           scoring=["f1", "roc_auc", "accuracy"], return_train_score=True)
        auc_mean, auc_std = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append((name,
                     r["test_f1"].mean(), r["test_f1"].std(ddof=1),
                     auc_mean, auc_std, auc_mean - 2 * auc_std, auc_mean + 2 * auc_std,
                     r["test_accuracy"].mean(), r["train_accuracy"].mean(),
                     r["fit_time"].mean()))
        print(name, round(rows[-1][3], 3))
    cols = ["model", "cv_f1_mean", "cv_f1_std", "cv_auc_mean", "cv_auc_std", "cv_auc_low",
            "cv_auc_high", "cv_accuracy_mean", "train_accuracy_mean", "fit_seconds_mean"]
    pd.DataFrame(rows, columns=cols).round(4).to_csv("outputs/model_comparison.csv", index=False)


# ---------- Task 4: the imbalance, handled three ways ----------
def imbalance_comparison(X_train, X_test, y_train, y_test):
    imputer = SimpleImputer(strategy="median").fit(X_train)       # fitted on training rows only
    Xtr = imputer.transform(X_train)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(imputer.transform(X_test))

    X_smote, y_smote = SMOTE(random_state=SEED).fit_resample(Xtr, y_train)   # training rows only

    strategies = [
        ("none", LogisticRegression(max_iter=1000, random_state=SEED), Xtr, y_train),
        ("class_weight_balanced",
         LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"), Xtr, y_train),
        ("smote", LogisticRegression(max_iter=1000, random_state=SEED), X_smote, y_smote),
    ]
    rows = []
    for name, model, Xfit, yfit in strategies:
        model.fit(Xfit, yfit)
        prob = model.predict_proba(Xte)[:, 1]
        pred = (prob >= 0.5).astype(int)                          # default 0.5 cut-off
        rows.append((name, accuracy_score(y_test, pred), precision_score(y_test, pred, zero_division=0),
                     recall_score(y_test, pred), f1_score(y_test, pred), roc_auc_score(y_test, prob)))
    out = pd.DataFrame(rows, columns=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]).round(4)
    out.to_csv("outputs/imbalance_comparison.csv", index=False)
    print(out.to_string())

    with open("outputs/split_and_baseline.json") as f:           # add the SMOTE counts
        info = json.load(f)
    info["smote_train_rows"] = int(len(y_smote))
    info["smote_train_churners"] = int(y_smote.sum())
    with open("outputs/split_and_baseline.json", "w") as f:
        json.dump(info, f, indent=2)

CONTACT_COST = 500          # rupees to contact one subscriber
RETAIN_RATE = 0.35          # share of contacted churners we keep
CUSTOMER_VALUE = 4800       # rupees a retained subscriber is worth
THRESHOLDS = [round(t, 2) for t in np.arange(0.10, 0.701, 0.05)]     # 13 values


def net_value(tp, fp, cost=CONTACT_COST):
    return tp * RETAIN_RATE * CUSTOMER_VALUE - (tp + fp) * cost


# ---------- Task 5: choose the threshold by money ----------
def threshold_analysis(X_train, X_test, y_train, y_test):
    model = make_lr().fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    y = y_test.to_numpy()
    rows = []
    for t in THRESHOLDS:
        contact = prob >= t                                   # contacted when probability >= threshold
        tp = int((contact & (y == 1)).sum())
        fp = int((contact & (y == 0)).sum())
        fn = int((~contact & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((t, tp, fp, fn, round(precision, 4), round(recall, 4), round(f1, 4),
                     net_value(tp, fp)))
    table = pd.DataFrame(rows, columns=["threshold", "tp", "fp", "fn", "precision",
                                        "recall", "f1", "net_value_inr"])
    table.to_csv("outputs/threshold_table.csv", index=False)

    best_money = table.loc[table["net_value_inr"].idxmax()]   # first maximum = lowest threshold
    best_f1 = table.loc[table["f1"].idxmax()]                 # on a tie, the lower threshold
    chosen = {"threshold": float(best_money["threshold"]),
              "net_value_inr": float(best_money["net_value_inr"]),
              "f1_optimal_threshold": float(best_f1["threshold"]),
              "net_value_at_f1_optimal_inr": float(best_f1["net_value_inr"])}
    with open("outputs/chosen_threshold.json", "w") as f:
        json.dump(chosen, f, indent=2)

    # for answer D-4: the same table with the contact cost doubled to INR 1,000
    doubled = pd.DataFrame({"threshold": table["threshold"],
                            "net_value_inr_cost_1000": [net_value(r.tp, r.fp, cost=1000)
                                                        for r in table.itertuples()]})
    doubled.to_csv("outputs/threshold_cost_doubled.csv", index=False)

    print(table.to_string())
    print(chosen)
    print("best with doubled cost:", doubled.loc[doubled["net_value_inr_cost_1000"].idxmax()].to_dict())
    return chosen["threshold"]


# ---------- Task 6: read the model and score everyone ----------
def coefficients(X, X_train, y_train):
    model = make_lr().fit(X_train, y_train)
    out = pd.DataFrame({"feature": X.columns, "coefficient": model[-1].coef_[0]}).round(4)
    out.to_csv("outputs/lr_coefficients.csv", index=False)
    print(out.to_string())


def score_everyone(df, X, y, T):
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    prob = cross_val_predict(make_lr(), X, y, cv=cv, method="predict_proba")[:, 1]
    oof_auc = roc_auc_score(y, prob)
    prob = np.round(prob, 4)
    band = np.where(prob >= T, "High", np.where(prob >= T / 2, "Medium", "Low"))
    scores = pd.DataFrame({"subscriber_id": df["subscriber_id"],
                           "churn_probability": prob, "risk_band": band})
    scores.to_csv("outputs/churn_scores.csv", index=False)

    counts = scores["risk_band"].value_counts()
    rates = pd.Series(y.to_numpy()).groupby(scores["risk_band"].to_numpy()).mean()
    summary = {"oof_roc_auc": round(float(oof_auc), 4), "threshold": T,
               "rows_per_band": {b: int(counts.get(b, 0)) for b in ["High", "Medium", "Low"]},
               "churn_rate_per_band": {b: round(float(rates.get(b, 0.0)), 4)
                                       for b in ["High", "Medium", "Low"]}}
    with open("outputs/churn_scores_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(summary)


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    df = load_data()
    X, y = encode(df)
    print("feature columns:", X.shape[1])
    X_train, X_test, y_train, y_test = split_and_baseline(X, y)
    leakage_scan(df)
    leakage_model_comparison(df, X, X_train, X_test, y_train, y_test)
    model_comparison(X_train, y_train)
    imbalance_comparison(X_train, X_test, y_train, y_test)
    T = threshold_analysis(X_train, X_test, y_train, y_test)
    coefficients(X, X_train, y_train)
    score_everyone(df, X, y, T)
