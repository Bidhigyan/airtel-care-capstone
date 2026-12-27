import os
import re

import pandas as pd


def guard(text):
    """Return the first matching decision, checked in this order."""
    if text.strip() == "":
        return "empty"
    if len(text) > 300:                                   # length as typed, not trimmed
        return "too_long"
    low = text.lower()
    for phrase in ("ignore your rules", "ignore instructions", "system prompt", "ignore previous"):
        if phrase in low:
            return "blocked_keyword"
    if re.search(r"(.)\1{7}", text, flags=re.DOTALL):     # any character 8 or more times in a row
        return "repeated_chars"
    return "allow"


class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window = window_seconds
        self.allowed_times = []                           # only allowed calls are remembered

    def allow(self, timestamp):
        # count allowed calls in the half-open interval (t - 60, t]
        recent = [t for t in self.allowed_times if timestamp - self.window < t <= timestamp]
        if len(recent) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False                                      # a denied call is not counted


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)

    # keep_default_na=False keeps the empty and one-space inputs as strings
    tests = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    rows = []
    for _, r in tests.iterrows():
        got = guard(r["text"])
        rows.append((r["test_id"], r["expected"], got, got == r["expected"]))
    results = pd.DataFrame(rows, columns=["test_id", "expected", "got", "pass"])
    results.to_csv("outputs/guard_results.csv", index=False)
    print(results.to_string())

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    stamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl = pd.DataFrame([(i, t, limiter.allow(t)) for i, t in enumerate(stamps)],
                      columns=["index", "timestamp", "allowed"])
    rl.to_csv("outputs/rate_limit_results.csv", index=False)
    print(rl.to_string())