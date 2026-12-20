import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load():
    t = pd.read_csv("data/clean/tickets.csv")
    closed = t[t["resolution_hours"].notna()].copy()      # file order is kept
    closed["created_at"] = pd.to_datetime(closed["created_at"])
    return closed


# ---------- Task 1: descriptives and outliers ----------
def descriptives(x):
    rows = [("n", len(x)), ("mean", x.mean()), ("median", x.median()),
            ("std_sample", x.std(ddof=1)), ("std_population", x.std(ddof=0)),
            ("skew", x.skew()), ("q1", x.quantile(0.25)), ("q3", x.quantile(0.75))]
    pd.DataFrame(rows, columns=["metric", "value"]).round(4).to_csv(
        "outputs/descriptives.csv", index=False)


def outliers(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [("IQR", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)                    # population std
    rows.append(("z-score", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv(
        "outputs/outliers.csv", index=False)


# ---------- Task 2: sampling and the central limit theorem ----------
def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)
    samples = {
        "srs": df.sample(400, random_state=7),
        "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
        "convenience": df.sort_values(["city", "ticket_id"]).head(400),
    }
    rows = []
    for name, s in samples.items():
        share = s["city"].value_counts(normalize=True).reindex(pop_share.index, fill_value=0)
        tvd = 0.5 * (share - pop_share).abs().sum()
        rows.append((name, len(s), abs(s["resolution_hours"].mean() - pop_mean), tvd))
    pd.DataFrame(rows, columns=["method", "n", "mean_error", "city_tvd"]).round(4).to_csv(
        "outputs/sampling.csv", index=False)


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    empirical = means.std(ddof=1)
    theoretical = values.std(ddof=0) / np.sqrt(50)
    out = {"empirical_sd_of_means": round(float(empirical), 4),
           "theoretical_se": round(float(theoretical), 4),
           "ratio": round(float(empirical / theoretical), 4),
           "skew_of_means": round(float(pd.Series(means).skew()), 4),
           "skew_of_population": round(float(pd.Series(values).skew()), 4)}
    with open("outputs/clt.json", "w") as f:
        json.dump(out, f, indent=2)


# ---------- Task 3: five hypothesis tests ----------
def decision(p):
    return "reject_H0" if p < 0.05 else "fail_to_reject_H0"


def t_pvalue(t, df):
    return 2 * stats.t.sf(abs(t), df)                     # two-sided


def hypothesis_tests(df):
    x = df["resolution_hours"].to_numpy()
    rows = []

    # T1: one sample, H0 mean = 24
    n = len(x)
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    p = t_pvalue(t1, n - 1)
    rows.append(("T1", "mean resolution time = 24 hours", t1, n - 1, p, decision(p)))

    # T2: weekday vs weekend (Welch standard error, df = n1 + n2 - 2)
    weekday = df.loc[df["created_at"].dt.day_of_week < 5, "resolution_hours"].to_numpy()
    weekend = df.loc[df["created_at"].dt.day_of_week >= 5, "resolution_hours"].to_numpy()
    n1, n2 = len(weekday), len(weekend)
    t2 = (weekday.mean() - weekend.mean()) / np.sqrt(weekday.var(ddof=1) / n1 + weekend.var(ddof=1) / n2)
    p = t_pvalue(t2, n1 + n2 - 2)
    rows.append(("T2", "weekday mean = weekend mean", t2, n1 + n2 - 2, p, decision(p)))

    # T3: paired, hours_before - hours_after for the 30 agents
    agents = pd.read_csv("data/agents.csv")
    d = (agents["hours_before"] - agents["hours_after"]).to_numpy()
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    p = t_pvalue(t3, len(d) - 1)
    rows.append(("T3", "mean before-after difference = 0", t3, len(d) - 1, p, decision(p)))

    # T4: one-way ANOVA across the four metro cities
    metro = df[df["city"].isin(METROS)]
    groups = [metro.loc[metro["city"] == c, "resolution_hours"].to_numpy() for c in METROS]
    f_stat, p = stats.f_oneway(*groups)
    rows.append(("T4", "equal mean resolution time in four cities", f_stat, len(METROS) - 1, p, decision(p)))

    # T5: chi-square test of independence, city against channel
    table = pd.crosstab(metro["city"], metro["channel"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    rows.append(("T5", "channel mix independent of city", chi2, dof, p, decision(p)))

    pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"]) \
        .to_csv("outputs/hypothesis_tests.csv", index=False)


# ---------- Task 4: intervals and error rates ----------
def confidence_intervals(df):
    rows = []
    for city in METROS:
        v = df.loc[df["city"] == city, "resolution_hours"].to_numpy()
        n = len(v)
        half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, v.mean(), v.mean() - half, v.mean() + half))
    pd.DataFrame(rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).round(4).to_csv(
        "outputs/confidence_intervals.csv", index=False)


def error_rates(values):
    rows = []
    for true_mean, size in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean          # shift so the mean is true_mean
        rng = np.random.default_rng(11)                   # fresh for each scenario
        crit = stats.t.ppf(0.975, size - 1)
        rejected = 0
        for _ in range(2000):
            s = rng.choice(pop, size=size, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(size))
            rejected += abs(t) > crit
        rows.append((true_mean, size, rejected / 2000))
    pd.DataFrame(rows, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        "outputs/error_rates.csv", index=False)


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    closed = load()
    hours = closed["resolution_hours"].to_numpy()
    print("closed tickets:", len(closed))                 # expect 3492
    descriptives(closed["resolution_hours"])
    outliers(closed["resolution_hours"])
    sampling(closed)
    clt(hours)
    hypothesis_tests(closed)
    confidence_intervals(closed)
    error_rates(hours)
    print("done")