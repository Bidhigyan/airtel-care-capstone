import json
import os

import pandas as pd

URGENCY_RANK = {"urgent": 0, "normal": 1, "low": 2}
BAND_RANK = {"High": 0, "Medium": 1, "Low": 2}
QUEUE_SIZE = 25


def churn_rate(subscriber_ids, churned):
    """Share of DISTINCT subscribers in the queue who churned."""
    distinct = pd.Series(subscriber_ids).drop_duplicates()
    return float(churned.loc[distinct].mean()), len(distinct)


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    results = pd.read_csv("outputs/extraction_results.csv")
    accepted = results[results["status"] == "accepted"]                    # 293 rows
    tickets = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv")
    churned = features.set_index("subscriber_id")["churned"]

    df = (accepted.merge(tickets, on="ticket_id")
                  .merge(scores, on="subscriber_id"))
    df["u"] = df["urgency"].map(URGENCY_RANK)
    df["b"] = df["risk_band"].map(BAND_RANK)

    # sort on the whole key tuple, so no tie remains (ticket_id is unique)
    urgency_only = df.sort_values(["u", "created_at", "ticket_id"]).head(QUEUE_SIZE)
    risk_aware = df.sort_values(["u", "b", "created_at", "ticket_id"]).head(QUEUE_SIZE)

    risk_aware[["ticket_id", "subscriber_id", "urgency", "issue_type",
                "risk_band", "churn_probability"]].to_csv("outputs/priority_queue.csv", index=False)

    base = float(churned.mean())
    u_rate, u_n = churn_rate(urgency_only["subscriber_id"], churned)
    r_rate, r_n = churn_rate(risk_aware["subscriber_id"], churned)
    evaluation = {
        "base_churn_rate": round(base, 4),
        "urgency_only_distinct_subscribers": u_n,
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": r_n,
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(r_rate / base, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(evaluation, f, indent=2)
    print(evaluation)
    print(risk_aware.head(3)[["ticket_id", "subscriber_id", "urgency", "issue_type",
                              "risk_band", "churn_probability"]].to_string())