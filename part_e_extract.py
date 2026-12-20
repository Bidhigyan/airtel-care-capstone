import json
import os

import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {"billing": "billing", "router": "technical", "roaming": "technical",
                     "sim": "technical", "cancellation": "cancellation", "other": "other"}


def extract(ticket_id, text, max_attempts):
    """Ask the model up to max_attempts times; return one result dictionary."""
    feedback, reason, prompt_chars = "", "", 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)
        try:
            result = parse(raw)
        except ValueError:
            reason = "parse"
            feedback = "Your previous response was invalid: it was not a single JSON object."
            continue
        problems = check(result)
        if problems:
            reason = "validation"
            feedback = "Your previous response was invalid: " + "; ".join(problems) + "."
            continue
        return {"ticket_id": ticket_id, "status": "accepted", "attempts": attempt,
                "failure_reason": "", "issue_type": result["issue_type"],
                "urgency": result["urgency"], "prompt_chars": prompt_chars}
    return {"ticket_id": ticket_id, "status": "rejected", "attempts": max_attempts,
            "failure_reason": reason, "issue_type": "", "urgency": "",
            "prompt_chars": prompt_chars}


def run(sample, max_attempts):
    return [extract(tid, text, max_attempts) for tid, text in sample]


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300)
    raw_texts = tickets["text"].tolist()
    clean_texts = [clean_for_prompt(t) for t in raw_texts]
    sample = list(zip(tickets["ticket_id"], clean_texts))

    # prompt cleaning saving
    before, after = sum(len(t) for t in raw_texts), sum(len(t) for t in clean_texts)
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": before, "chars_after": after,
                   "reduction_pct": round(100 * (before - after) / before, 2)}, f, indent=2)

    # trade-off across max_attempts 1, 2, 3
    rows, results_by_attempts = [], {}
    for m in (1, 2, 3):
        res = run(sample, m)
        results_by_attempts[m] = res
        accepted = sum(r["status"] == "accepted" for r in res)
        rows.append((m, accepted, len(res) - accepted,
                     round(sum(r["attempts"] for r in res) / len(res), 4),
                     sum(r["prompt_chars"] for r in res)))
    tradeoff = pd.DataFrame(rows, columns=["max_attempts", "accepted", "rejected",
                                           "mean_attempts", "prompt_chars"])
    tradeoff.to_csv("outputs/extraction_tradeoff.csv", index=False)
    print(tradeoff.to_string())

    # detailed results and quality for max_attempts = 2
    res2 = pd.DataFrame(results_by_attempts[2])
    res2[["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]].to_csv(
        "outputs/extraction_results.csv", index=False)

    expected = tickets.set_index("ticket_id")["category"].map(CATEGORY_TO_ISSUE)
    ok = res2[res2["status"] == "accepted"]
    agreement = float((ok["issue_type"].to_numpy() == expected.loc[ok["ticket_id"]].to_numpy()).mean())
    with open("outputs/extraction_quality.json", "w") as f:
        json.dump({"accepted": int(len(ok)), "issue_type_agreement": round(agreement, 4)}, f, indent=2)
    print("accepted:", len(ok), "agreement:", round(agreement, 4))