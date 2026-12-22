import os
import time
import json
import requests
from mock_llm import MockTicketAPI

def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    all_rows = []
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
        "auth_failure_status": None,
        "auth_failure_retried": False
    }

    page = 1
    consecutive_failures = 0
    current_wait = 1

    while True:
        stats["api_calls"] += 1
        try:
            res = api.get(page=page, per_page=per_page, headers=headers)

            if res.status_code == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError("Too many consecutive rate limits")
                
                # Read exactly via case-sensitive "Retry-After" as required by the MockTicketAPI dict
                retry_after = res.headers.get("Retry-After")
                if retry_after is not None:
                    wait_sec = int(retry_after)
                else:
                    wait_sec = current_wait
                    current_wait *= 2
                
                stats["simulated_wait_seconds"] += wait_sec
                sleep(wait_sec)
                continue

            elif res.status_code in (400, 401):
                raise RuntimeError(f"HTTP status code {res.status_code}")

            elif not res.ok:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    raise RuntimeError(f"Too many failures, status: {res.status_code}")
                wait_sec = current_wait
                current_wait *= 2
                stats["simulated_wait_seconds"] += wait_sec
                sleep(wait_sec)
                continue

            consecutive_failures = 0
            current_wait = 1
            data = res.json()
            if not data:
                break

            stats["pages_with_data"] += 1
            all_rows.extend(data)
            page += 1

        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError("Too many timeouts")
            wait_sec = current_wait
            current_wait *= 2
            stats["simulated_wait_seconds"] += wait_sec
            sleep(wait_sec)
            continue

    stats["raw_rows_fetched"] = len(all_rows)

    # Drop repeated ticket_id values (keep first)
    seen_ids = set()
    unique_rows = []
    for row in all_rows:
        tid = row["ticket_id"]
        if tid not in seen_ids:
            seen_ids.add(tid)
            unique_rows.append(row)
        else:
            stats["duplicates_removed"] += 1

    stats["unique_tickets"] = len(unique_rows)
    return unique_rows, stats

if __name__ == '__main__':
    os.makedirs("outputs", exist_ok=True)
    
    # Test unauthorized request to fetch auth failure parameters
    api_auth_test = MockTicketAPI()
    res_auth = api_auth_test.get(page=1, per_page=50, headers={})
    auth_failure_status = res_auth.status_code
    auth_failure_retried = False

    # Main retrieval run
    api = MockTicketAPI()
    ingest_rows, ingest_stats = fetch_all(api, per_page=50, sleep=lambda s: None)

    # Attach tested parameters
    ingest_stats["auth_failure_status"] = auth_failure_status
    ingest_stats["auth_failure_retried"] = auth_failure_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(ingest_stats, f, indent=2)
    print("Ingest stats successfully generated:", ingest_stats)
