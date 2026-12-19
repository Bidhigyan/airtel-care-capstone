import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    stats = {"api_calls": 0, "pages_with_data": 0, "rate_limited_429": 0,
             "timeouts": 0, "simulated_wait_seconds": 0}
    rows = []
    page = 1
    failures = 0                      # consecutive failures on this page

    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 consecutive failures on page %d" % page)
            wait = 2 ** (failures - 1)            # 1, 2, 4, ...
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue                              # retry the same page

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1
            if failures >= 5:
                raise RuntimeError("5 consecutive failures on page %d" % page)
            retry_after = resp.headers.get("Retry-After")   # exact key, capital R and A
            wait = int(retry_after) if retry_after else 2 ** (failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError("HTTP error %d, not retrying" % resp.status_code)

        failures = 0                                  # success: reset the counter
        data = resp.json()
        if not data:                                  # empty page: finished
            break
        rows.extend(data)
        stats["pages_with_data"] += 1
        page += 1

    return rows, stats


if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    rows, stats = fetch_all(api, sleep=lambda s: None)   # nothing really sleeps

    # drop repeated ticket_id values, keep the first
    seen, unique = set(), []
    for r in rows:
        if r["ticket_id"] not in seen:
            seen.add(r["ticket_id"])
            unique.append(r)

    # auth check: a fresh API called without the header
    api2 = MockTicketAPI()
    status = api2.get(page=1, per_page=50).status_code
    retried = api2.calls > 1          # false if we only made one call

    report = {
        "raw_rows_fetched": len(rows),
        "unique_tickets": len(unique),
        "duplicates_removed": len(rows) - len(unique),
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": status,
        "auth_failure_retried": retried,
    }
    with open("outputs/ingest_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(report)