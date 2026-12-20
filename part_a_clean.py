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

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    report = audit(raw, plans)
    report.to_csv("outputs/audit_report.csv", index=False)
    print(report)