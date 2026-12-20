import pandas as pd

MISSING = ["", "NA", "null", "None"]

# Copy this from the brief exactly. Check that "one-year" and "two-year"
# were not split by the PDF's line wrap.
SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}


def safe_int(value):
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def is_missing(value):
    return value is None or str(value).strip() in MISSING


def validate_record(record, schema):
    """Return a list of (field, rule) pairs that this record breaks."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)

        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue                       # no further checks on this field

        # type check; number becomes the converted value
        if rules["type"] == "int":
            number = safe_int(value)
        elif rules["type"] == "float":
            number = safe_float(value)
        else:
            number = None
        if rules["type"] in ("int", "float") and number is None:
            problems.append((field, "type"))
            continue

        # min, max, allowed (in this order)
        if "min" in rules and number < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and number > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and value not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def run_stage(df, stage):
    """Validate every row; return (list of report rows, rows_with_any_violation)."""
    counts, bad_rows = {}, 0
    for record in df.to_dict("records"):
        problems = validate_record(record, SCHEMA)
        if problems:
            bad_rows += 1
        for pair in problems:
            counts[pair] = counts.get(pair, 0) + 1
    rows = [(stage, f, r, n) for (f, r), n in sorted(counts.items())]
    rows.append((stage, "ALL", "rows_with_any_violation", bad_rows))
    return rows


if __name__ == "__main__":
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    for row in run_stage(raw, "raw"):
        print(row)