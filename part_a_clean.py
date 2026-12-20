import os
import pandas as pd

MISSING = ["", "NA", "null", "None"]

def is_missing(series):
    """True where a value is empty after trimming, or a placeholder."""
    return series.str.strip().isin(MISSING)

def audit(raw, plans):
    checks = []

    checks.append(("rows", len(raw)))
    checks.append(("exact_duplicate_rows", int(raw.duplicated().sum())))

    no_exact = raw.drop_duplicates()
    checks.append(("key_duplicate_rows_after_exact",
                   int(no_exact.duplicated(subset="subscriber_id").sum())))

    checks.append(("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())))
    checks.append(("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())))
    checks.append(("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())))
    checks.append(("missing_plan_id", int(is_missing(raw["plan_id"]).sum())))

    checks.append(("contract_distinct_raw", int(raw["contract"].nunique())))
    checks.append(("city_distinct_raw", int(raw["city"].nunique())))

    # turn text into numbers; placeholders become NaN
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")

    checks.append(("tenure_out_of_range", int(((tenure < 1) | (tenure > 72)).sum())))
    checks.append(("monthly_charges_not_positive", int((charges <= 0).sum())))

    # TODO: billing_total_mismatch
    ok = (tenure >= 1) & (tenure <= 72) & (charges > 0)
    mismatch = int((total[ok] != tenure[ok] * charges[ok]).sum())
    checks.append(("billing_total_mismatch", mismatch))
    #   count rows where total != tenure * charges

    # TODO: unparseable_signup_date
    #   pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum()
    bad_dates = int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())
    checks.append(("unparseable_signup_date", bad_dates))

    # TODO: unknown_plan_id
    #   plan_id is NOT empty and NOT in plans["plan_id"]
    pid = raw["plan_id"].str.strip()
    unknown_plans = int(((pid != "") & ~pid.isin(plans["plan_id"])).sum())
    checks.append(("unknown_plan_id", unknown_plans))

    return pd.DataFrame(checks, columns=["check", "value"])

import hashlib
import json
import os
import random

import numpy as np

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import run_stage

FINAL_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
              "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
              "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
              "tenure_months_imputed", "monthly_charges_inr_imputed",
              "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel",
               "priority", "city", "agent_id", "resolution_hours", "text"]

# 10 Cleaning Rules -
def trim_all(df):                                  # rule 1
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def mark_missing(df):                              # rule 2
    df = df.copy()
    for c in df.columns:
        if c == "cancellation_reason":             # empty is legitimate here
            continue
        df[c] = df[c].mask(df[c].isin(MISSING), np.nan)
    return df


def normalise_text(df):                            # rule 3
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower()
                      .str.replace(" ", "-", regex=False)
                      .str.replace("mnth-to-month", "month-to-month", regex=False))
    df["city"] = df["city"].str.title()
    return df


def drop_duplicates(df):                           # rule 4
    n0 = len(df)
    df = df.drop_duplicates()
    exact = n0 - len(df)
    df = df.copy()
    df["_order"] = range(len(df))                  # remembers the file order for ties
    df = df.sort_values(["subscriber_id", "last_updated", "_order"])
    n1 = len(df)
    df = df.drop_duplicates(subset="subscriber_id", keep="last").drop(columns="_order")
    return df, exact, n1 - len(df)


def reject_bad_plans(df, plans):                   # rule 5
    valid = set(plans["plan_id"])
    missing = df["plan_id"].isna()
    unknown = ~missing & ~df["plan_id"].isin(valid)
    rejected = ([("subscriber", i, "missing_plan_id") for i in df.loc[missing, "subscriber_id"]] +
                [("subscriber", i, "unknown_plan_id") for i in df.loc[unknown, "subscriber_id"]])
    return df[~missing & ~unknown].copy(), rejected


def convert_numeric(df):                           # rule 6
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d",
              "total_billed_inr", "retention_offer_declined", "churned"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def impute(df):                                    # rule 7
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()          # flag BEFORE filling
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_median = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_median)
    return df


def fix_dates(df):                                 # rule 8
    df = df.copy()
    d = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def flag_billing(df):                              # rule 9
    df = df.copy()
    usable = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    expected = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = usable & (df["total_billed_inr"] != expected)
    return df


def clean_subscribers(raw, plans):                 # runs rules 1 to 10 in order
    df = trim_all(raw.copy())
    df = mark_missing(df)
    df = normalise_text(df)
    df, exact, stale = drop_duplicates(df)
    df, rejected = reject_bad_plans(df, plans)
    df = convert_numeric(df)
    df = impute(df)
    df = fix_dates(df)
    df = flag_billing(df)
    df = df.sort_values("subscriber_id").reset_index(drop=True)      # rule 10
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    info = {
        "exact_duplicates_dropped": exact,
        "stale_key_duplicates_dropped": stale,
        "rejected_subscribers": len(rejected),
        "imputed_tenure_months": int(df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(df["signup_date_invalid"].sum()),
        "subscribers_out": len(df),
    }
    return df[FINAL_COLS], info, rejected

#Tickets, Usage and the Imputation Experiment
def clean_tickets(clean_subs):
    api = MockTicketAPI()
    rows, _ = fetch_all(api, sleep=lambda s: None)
    t = pd.DataFrame(rows).drop_duplicates(subset="ticket_id", keep="first")
    keep = t["subscriber_id"].isin(set(clean_subs["subscriber_id"]))
    rejected = [("ticket", i, "orphan_subscriber") for i in t.loc[~keep, "ticket_id"]]
    t = t[keep].copy()
    t["created_at"] = pd.to_datetime(t["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    t = t.sort_values("ticket_id").reset_index(drop=True)
    return t[TICKET_COLS], rejected


def clean_usage(clean_subs):
    u = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    keep = u["subscriber_id"].isin(set(clean_subs["subscriber_id"]))
    rejected = [("monthly_usage", s + "|" + m, "orphan_subscriber")
                for s, m in zip(u.loc[~keep, "subscriber_id"], u.loc[~keep, "month"])]
    return u[keep].copy(), rejected


def imputation_experiment(df):
    pool = (df[~df["monthly_charges_inr_imputed"]]
            .sort_values("subscriber_id").reset_index(drop=True))
    rng = random.Random(7)
    hidden = rng.sample(range(len(pool)), 200)
    is_hidden = pool.index.isin(hidden)
    known, test = pool[~is_hidden], pool[is_hidden]
    truth = test["monthly_charges_inr"]
    plan_median = known.groupby("plan_id")["monthly_charges_inr"].median()
    guesses = {
        "global_mean": known["monthly_charges_inr"].mean(),
        "global_median": known["monthly_charges_inr"].median(),
        "plan_median": test["plan_id"].map(plan_median),
    }
    rows = [(name, round(float((truth - g).abs().mean()), 2)) for name, g in guesses.items()]
    return pd.DataFrame(rows, columns=["strategy", "mae_inr"])


def sha256_file(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)

    audit(raw, plans).to_csv("outputs/audit_report.csv", index=False)

    hashes = []                                    # two full runs must give the same file
    for _ in range(2):
        subs, info, rej_subs = clean_subscribers(raw, plans)
        subs.to_csv("data/clean/subscribers.csv", index=False)
        hashes.append(sha256_file("data/clean/subscribers.csv"))

    tickets, rej_tickets = clean_tickets(subs)
    tickets.to_csv("data/clean/tickets.csv", index=False)
    usage, rej_usage = clean_usage(subs)
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    rejected = pd.DataFrame(rej_subs + rej_tickets + rej_usage,
                            columns=["entity", "record_id", "reason"])
    rejected.to_csv("outputs/rejected_rows.csv", index=False)

    info.update({"tickets_out": len(tickets), "usage_rows_out": len(usage),
                 "rejected_tickets": len(rej_tickets), "rejected_usage_rows": len(rej_usage),
                 "sha256_run1": hashes[0], "sha256_run2": hashes[1]})
    with open("outputs/clean_log.json", "w") as f:
        json.dump({k: (int(v) if not isinstance(v, str) else v) for k, v in info.items()}, f, indent=2)

    imputation_experiment(subs).to_csv("outputs/imputation_experiment.csv", index=False)

    clean_str = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    report = run_stage(raw, "raw") + run_stage(clean_str, "clean")
    pd.DataFrame(report, columns=["stage", "field", "rule", "violations"]) \
        .to_csv("outputs/validation_report.csv", index=False)
    print(info)

    



"""if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    report = audit(raw, plans)
    report.to_csv("outputs/audit_report.csv", index=False)
    print(report)"""