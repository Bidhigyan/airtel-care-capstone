"""Reconcile the SQL answers with pandas and DuckDB.

Why a difference of 0.01 can appear: SQLite's ROUND rounds a half away from zero,
while pandas' round sends an exact half to the even digit. For example, the q08 row
of S1861 is -15.63 in SQLite and -15.62 in pandas. So numbers are compared with
abs(a - b) <= 0.01 + 1e-9, which also allows for floating-point error.
"""
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def load_queries():
    text = open("queries.sql", encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {n: s.strip().rstrip(";") for n, s in zip(parts[1::2], parts[2::2])}


def same(a, b, keys):
    """True when two result tables agree: same shape, same columns, numbers within TOL."""
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    if keys:
        a = a.sort_values(keys).reset_index(drop=True)
        b = b.sort_values(keys).reset_index(drop=True)
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.allclose(a[c].astype(float).to_numpy(), b[c].astype(float).to_numpy(),
                               atol=TOL, rtol=0, equal_nan=True):
                return False
        elif not (a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()).all():
            return False
    return True


# ---------- pandas versions ----------
def pandas_q02(subs, plans):
    m = subs.merge(plans[["plan_id"]], on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "count"),
                                 avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = 100.0 * g["churned"] / g["subscribers"]
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].round(2)


def pandas_q03(subs, plans):
    m = plans.merge(subs[["subscriber_id", "plan_id"]], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"])["subscriber_id"].count().reset_index()
    return g.rename(columns={"subscriber_id": "subscribers"})


def pandas_q05(tickets):
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(billing) + len(router),
                          "n_union": len(billing | router),
                          "n_intersect": len(billing & router),
                          "n_billing_only": len(billing - router)}])


def pandas_q07(subs):
    d = subs.sort_values(["city", "monthly_charges_inr", "subscriber_id"],
                         ascending=[True, False, True]).copy()
    grp = d.groupby("city")
    d["row_num"] = grp.cumcount() + 1
    d["rnk"] = grp["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    d["dense_rnk"] = grp["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    d["city_avg_charges_inr"] = grp["monthly_charges_inr"].transform("mean").round(2)
    d = d[d["row_num"] <= 3]
    return d[["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk",
              "dense_rnk", "city_avg_charges_inr"]].reset_index(drop=True)


def pandas_q08(usage):
    u = usage.sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["prev"] = g.shift(1)
    u["avg3"] = g.transform(lambda s: s.rolling(3, min_periods=1).mean())
    u = u[u["month"] == "2026-10"].copy()
    u["usage_change_pct"] = (100.0 * (u["data_gb"] - u["prev"]) / u["prev"]).round(2)
    u["usage_3m_avg_gb"] = u["avg3"].round(2)
    u = u.rename(columns={"data_gb": "usage_oct_gb", "prev": "usage_sep_gb"})
    return u[["subscriber_id", "usage_oct_gb", "usage_sep_gb",
              "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


def timed(fn):
    t0 = time.perf_counter()
    result = fn()
    return result, round(time.perf_counter() - t0, 4)


if __name__ == "__main__":
    q = load_queries()
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")

    subs = pd.read_sql_query("SELECT * FROM subscribers", con)
    plans = pd.read_sql_query("SELECT * FROM plans", con)
    tickets = pd.read_sql_query("SELECT * FROM tickets", con)
    usage = pd.read_sql_query("SELECT * FROM monthly_usage", con)

    def run_sql(name):
        return pd.read_sql_query(q[name], con)

    # q01 without LIMIT / OFFSET
    unpaged = re.sub(r"\s*LIMIT\s+\d+\s+OFFSET\s+\d+", "", q["q01_filter"], flags=re.I)
    n_unpaged = len(pd.read_sql_query(unpaged, con))
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write(str(n_unpaged) + "\n")

    # SQL results (timing for q07 and q08 comes from here)
    sql02, sql03, sql05 = run_sql("q02_plan_summary"), run_sql("q03_plan_leftjoin"), run_sql("q05_set_operations")
    sql07, t_sqlite_07 = timed(lambda: run_sql("q07_top_per_city"))
    sql08, t_sqlite_08 = timed(lambda: run_sql("q08_usage_trend"))

    # pandas results
    pd02, pd03, pd05 = pandas_q02(subs, plans), pandas_q03(subs, plans), pandas_q05(tickets)
    pd07, t_pandas_07 = timed(lambda: pandas_q07(subs))
    pd08, t_pandas_08 = timed(lambda: pandas_q08(usage))

    # DuckDB: it finds the DataFrames by their variable names
    def duck(sql):
        subscribers, monthly_usage = subs, usage      # names used inside the SQL text
        return duckdb.sql(sql).df()

    duck07, t_duck_07 = timed(lambda: duck(q["q07_top_per_city"]))
    _, t_duck_08 = timed(lambda: duck(q["q08_usage_trend"]))

    rows = [
        ("q02_plan_summary", "pandas", len(sql02), len(pd02), same(sql02, pd02, ["plan_id"])),
        ("q03_plan_leftjoin", "pandas", len(sql03), len(pd03), same(sql03, pd03, ["plan_id"])),
        ("q05_set_operations", "pandas", len(sql05), len(pd05), same(sql05, pd05, [])),
        ("q07_top_per_city", "pandas", len(sql07), len(pd07), same(sql07, pd07, ["city", "row_num"])),
        ("q08_usage_trend", "pandas", len(sql08), len(pd08), same(sql08, pd08, ["subscriber_id"])),
        ("q07_top_per_city", "duckdb", len(sql07), len(duck07), same(sql07, duck07, ["city", "row_num"])),
    ]
    rec = pd.DataFrame(rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    rec.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(rec.to_string())

    comp = pd.DataFrame([
        ("sqlite", "q07", t_sqlite_07), ("sqlite", "q08", t_sqlite_08),
        ("pandas", "q07", t_pandas_07), ("pandas", "q08", t_pandas_08),
        ("duckdb", "q07", t_duck_07), ("duckdb", "q08", t_duck_08)],
        columns=["engine", "query", "seconds"])
    comp.to_csv("outputs/engine_comparison.csv", index=False)
    print(comp.to_string())
    print("q01 unpaged rows:", n_unpaged)
    con.close()