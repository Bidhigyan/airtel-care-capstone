import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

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

#10 Cleaning Rules -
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

