import os
import time
import json
import requests
import pandas as pd
import numpy as np

try:
    from IPython.display import display
except ImportError:
    def display(*args, **kwargs):
        for arg in args:
            print(arg)

# Fallback MockTicketAPI definition so the script runs correctly even if mock_llm doesn't export it
try:
    from mock_llm import MockTicketAPI
except ImportError:
    class FakeResponse:
        def __init__(self, status_code, payload=None, headers=None):
            self.status_code = status_code
            self._payload = payload
            self.headers = headers or {}
            self.ok = 200 <= status_code < 300
        def json(self):
            return self._payload

    class MockTicketAPI:
        TOKEN = "demo-key"
        def __init__(self, path="data/ticket_store.json"):
            with open(path, encoding="utf-8") as f:
                self.store = json.load(f)
            self.calls = 0
        def get(self, page=1, per_page=50, headers=None):
            self.calls += 1
            if (headers or {}).get("Authorization") != "Bearer " + self.TOKEN:
                return FakeResponse(401, {"error": "unauthorized"})
            if per_page > 100 or page < 1:
                return FakeResponse(400, {"error": "bad request"})
            if self.calls % 9 == 0:
                return FakeResponse(429, {"error": "too many requests"}, {"Retry-After": "2"})
            if self.calls == 14:
                raise requests.exceptions.Timeout("simulated read timeout")
            start = (page - 1) * per_page
            if page >= 8:
                start -= 12
            return FakeResponse(200, self.store[start:start + per_page])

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


# Let's perform the Subscribers Audit on the raw file
raw_subs = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)

# Read plans to verify plan_id
plans_df = pd.read_csv("data/plans.csv", dtype=str)
valid_plan_ids = set(plans_df["plan_id"].tolist())

audit_results = []

# 1. rows
audit_results.append(("rows", len(raw_subs)))

# 2. exact_duplicate_rows
exact_dups = raw_subs.duplicated(keep="first").sum()
audit_results.append(("exact_duplicate_rows", exact_dups))

# Deduplicate temporarily for the remaining schema audit
subs_dedup = raw_subs.drop_duplicates(keep="first").copy()

# 3. key_duplicate_rows_after_exact
key_dups = subs_dedup.duplicated(subset=["subscriber_id"], keep="first").sum()
audit_results.append(("key_duplicate_rows_after_exact", key_dups))

# To process individual rows:
def is_missing(val):
    v = str(val).strip()
    return v in ["", "NA", "null", "None", "NaN"]

# 4. missing_tenure_months
missing_tenure = subs_dedup["tenure_months"].apply(is_missing).sum()
audit_results.append(("missing_tenure_months", missing_tenure))

# 5. missing_monthly_charges_inr
missing_charges = subs_dedup["monthly_charges_inr"].apply(is_missing).sum()
audit_results.append(("missing_monthly_charges_inr", missing_charges))

# 6. missing_support_calls_30d
missing_calls = subs_dedup["support_calls_30d"].apply(is_missing).sum()
audit_results.append(("missing_support_calls_30d", missing_calls))

# 7. missing_plan_id
missing_plans = subs_dedup["plan_id"].apply(is_missing).sum()
audit_results.append(("missing_plan_id", missing_plans))

# 8. contract_distinct_raw
contract_distinct = subs_dedup["contract"].nunique()
audit_results.append(("contract_distinct_raw", contract_distinct))

# 9. city_distinct_raw
city_distinct = subs_dedup["city"].nunique()
audit_results.append(("city_distinct_raw", city_distinct))

# 10. tenure_out_of_range
def out_of_range_tenure(val):
    if is_missing(val): return False
    try:
        v = int(val)
        return v < 1 or v > 72
    except:
        return True
audit_results.append(("tenure_out_of_range", subs_dedup["tenure_months"].apply(out_of_range_tenure).sum()))

# 11. monthly_charges_not_positive
def not_pos_charges(val):
    if is_missing(val): return False
    try:
        v = float(val)
        return v <= 0
    except:
        return True
audit_results.append(("monthly_charges_not_positive", subs_dedup["monthly_charges_inr"].apply(not_pos_charges).sum()))

# 12. billing_total_mismatch
def billing_mismatch_check(row):
    t, m, b = row["tenure_months"], row["monthly_charges_inr"], row["total_billed_inr"]
    if is_missing(t) or is_missing(m) or is_missing(b): return False
    try:
        ten = int(t)
        chg = float(m)
        bill = float(b)
        if ten < 1 or ten > 72 or chg <= 0:
            return False
        return abs(bill - ten * chg) > 1e-2
    except:
        return False
audit_results.append(("billing_total_mismatch", subs_dedup.apply(billing_mismatch_check, axis=1).sum()))

# 13. unparseable_signup_date
def unparseable_date(val):
    if is_missing(val): return False
    try:
        pd.to_datetime(val, errors="raise")
        return False
    except:
        return True
audit_results.append(("unparseable_signup_date", subs_dedup["signup_date"].apply(unparseable_date).sum()))

# 14. unknown_plan_id
def unknown_plan(val):
    if is_missing(val): return False
    return val not in valid_plan_ids
audit_results.append(("unknown_plan_id", subs_dedup["plan_id"].apply(unknown_plan).sum()))

audit_df = pd.DataFrame(audit_results, columns=["check", "value"])
audit_df.to_csv("outputs/audit_report.csv", index=False)
display(audit_df)
