import os
import sqlite3

import pandas as pd

DB = "data/care.db"

SUB_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract",
            "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
            "signup_date", "cancellation_reason", "retention_offer_declined", "churned"]
TICKET_COLS = ["ticket_id", "subscriber_id", "created_at", "category", "channel",
               "priority", "city", "agent_id", "resolution_hours", "text"]


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")      # needed on EVERY connection
    return con


def to_rows(df):
    """DataFrame -> list of tuples, with every missing value turned into None (NULL)."""
    return [tuple(None if pd.isna(v) else v for v in row)
            for row in df.astype(object).itertuples(index=False, name=None)]


def load(con, table, df):
    marks = ",".join("?" * len(df.columns))
    con.executemany("INSERT INTO %s (%s) VALUES (%s)" % (table, ",".join(df.columns), marks),
                    to_rows(df))


def build():
    if os.path.exists(DB):
        os.remove(DB)                             # start fresh so the run is repeatable
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())

    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")[SUB_COLS].copy()
    subs["autopay"] = subs["autopay"].map({"Yes": 1, "No": 0})
    tickets = pd.read_csv("data/clean/tickets.csv")[TICKET_COLS]
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    # parents first, children after, so the foreign keys are satisfied
    load(con, "plans", plans)
    load(con, "agents", agents)
    load(con, "subscribers", subs)
    load(con, "tickets", tickets)
    load(con, "monthly_usage", usage)
    con.commit()

    counts = [(t, con.execute("SELECT COUNT(*) FROM " + t).fetchone()[0])
              for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(counts)
    return con


def sub_values(sid, phone, plan="P01", name="Test User"):
    return (sid, name, phone, "Delhi", plan, "month-to-month", 12, 499.0, 0, 1,
            "2026-01-01", None, 0, 0)


INSERT_SUB = ("INSERT INTO subscribers (%s) VALUES (%s)" %
              (",".join(SUB_COLS), ",".join("?" * len(SUB_COLS))))


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    tests = [
        ("fk_unknown_plan", INSERT_SUB, sub_values("S9001", "9000000001", plan="P99")),
        ("pk_duplicate", INSERT_SUB, sub_values("S0001", "9000000002")),
        ("unique_phone", INSERT_SUB, sub_values("S9003", existing_phone)),
        ("not_null_name", INSERT_SUB, sub_values("S9004", "9000000004", name=None)),
        ("fk_unknown_subscriber",
         "INSERT INTO tickets (%s) VALUES (%s)" % (",".join(TICKET_COLS), ",".join("?" * 10)),
         ("T9999", "S9999", "2026-08-02T10:00:00", "billing", "app", "Low",
          "Delhi", "A01", None, "test")),
    ]
    rows = []
    for name, sql, values in tests:
        try:
            con.execute(sql, values)
            rows.append((name, False, ""))
        except sqlite3.IntegrityError as e:
            rows.append((name, True, str(e)))
        con.rollback()                            # undo, so the counts stay unchanged

    # sixth test: defaults
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract,"
                " tenure_months, monthly_charges_inr, autopay, retention_offer_declined, churned)"
                " VALUES ('S9005','Test User','9000000005','Delhi','P01','month-to-month',"
                "12,499.0,1,0,0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers "
                                 "WHERE subscriber_id = 'S9005'").fetchone()
    rows.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    con.rollback()

    pd.DataFrame(rows, columns=["test", "raised", "message"]).to_csv(
        "outputs/constraint_tests.csv", index=False)
    print(pd.DataFrame(rows, columns=["test", "raised", "message"]).to_string())


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    connection = build()
    constraint_tests(connection)
    connection.close()