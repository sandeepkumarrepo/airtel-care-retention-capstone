import os
import re
import hashlib
import json
import random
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
    import requests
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

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

def safe_int(val):
    try:
        return int(float(val))
    except:
        return None

def safe_float(val):
    try:
        return float(val)
    except:
        return None

def validate_record(record, schema):
    violations = []
    for field, rules in schema.items():
        val = record.get(field)
        if val is None or str(val).strip() in ["", "NA", "null", "None", "NaN"]:
            if rules.get("required"):
                violations.append((field, "required"))
            continue
        val_str = str(val).strip()
        t = rules.get("type")
        parsed_val = None
        if t == "int":
            parsed_val = safe_int(val_str)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        elif t == "float":
            parsed_val = safe_float(val_str)
            if parsed_val is None:
                violations.append((field, "type"))
                continue
        else:
            parsed_val = val_str
        if "min" in rules:
            if parsed_val < rules["min"]:
                violations.append((field, "min"))
        if "max" in rules:
            if parsed_val > rules["max"]:
                violations.append((field, "max"))
        if "allowed" in rules:
            if parsed_val not in rules["allowed"]:
                violations.append((field, "allowed"))
    return violations

def clean_subscribers_workflow():
    raw_sub = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    for col in raw_sub.columns:
        raw_sub[col] = raw_sub[col].astype(str).str.strip().apply(lambda x: re.sub(r'\s+', ' ', x))
    missing_placeholders = {"", "NA", "null", "None", "NaN"}
    for col in raw_sub.columns:
        if col != "cancellation_reason":
            raw_sub[col] = raw_sub[col].apply(lambda x: "" if x in missing_placeholders else x)
    raw_sub["name"] = raw_sub["name"].apply(lambda x: x.title() if x else "")
    raw_sub["phone"] = raw_sub["phone"].apply(lambda x: "".join(filter(str.isdigit, x))[-10:] if x else "")

    def clean_contract(val):
        if not val: return ""
        v = val.lower().replace(" ", "-")
        if "mnth" in v:
            return "month-to-month"
        return v
    raw_sub["contract"] = raw_sub["contract"].apply(clean_contract)
    raw_sub["city"] = raw_sub["city"].apply(lambda x: x.title() if x else "")
    before_exact = len(raw_sub)
    raw_sub = raw_sub.drop_duplicates(keep="first")
    exact_dups_dropped = before_exact - len(raw_sub)
    before_stale = len(raw_sub)
    raw_sub["_temp_index"] = range(len(raw_sub))
    raw_sub = raw_sub.sort_values(by=["last_updated", "_temp_index"], ascending=[True, True])
    raw_sub = raw_sub.drop_duplicates(subset=["subscriber_id"], keep="last")
    stale_dups_dropped = before_stale - len(raw_sub)
    raw_sub = raw_sub.drop(columns=["_temp_index"])

    plans_df = pd.read_csv("data/plans.csv", dtype=str)
    clean_plans = set(plans_df["plan_id"].tolist())
    rejected_subs_log = []
    valid_mask = []
    for idx, row in raw_sub.iterrows():
        p_id = row["plan_id"]
        if p_id == "":
            rejected_subs_log.append(("subscriber", row["subscriber_id"], "missing_plan_id"))
            valid_mask.append(False)
        elif p_id not in clean_plans:
            rejected_subs_log.append(("subscriber", row["subscriber_id"], "unknown_plan_id"))
            valid_mask.append(False)
        else:
            valid_mask.append(True)
    raw_sub = raw_sub[valid_mask].copy()

    def clean_tenure(val):
        try:
            v = int(val)
            if 1 <= v <= 72:
                return v
        except:
            pass
        return None

    def clean_charges(val):
        try:
            v = float(val)
            if v > 0:
                return v
        except:
            pass
        return None

    def clean_calls(val):
        try:
            return int(val)
        except:
            pass
        return None

    raw_sub["tenure_months_clean"] = raw_sub["tenure_months"].apply(clean_tenure)
    raw_sub["monthly_charges_inr_clean"] = raw_sub["monthly_charges_inr"].apply(clean_charges)
    raw_sub["support_calls_30d_clean"] = raw_sub["support_calls_30d"].apply(clean_calls)
    raw_sub["tenure_months_imputed"] = raw_sub["tenure_months_clean"].isna()
    raw_sub["monthly_charges_inr_imputed"] = raw_sub["monthly_charges_inr_clean"].isna()
    raw_sub["support_calls_30d_imputed"] = raw_sub["support_calls_30d_clean"].isna()

    median_tenure = raw_sub["tenure_months_clean"].median()
    raw_sub["tenure_months"] = raw_sub["tenure_months_clean"].fillna(median_tenure).astype(int)
    median_calls = raw_sub["support_calls_30d_clean"].median()
    raw_sub["support_calls_30d"] = raw_sub["support_calls_30d_clean"].fillna(median_calls).astype(int)

    plan_medians = raw_sub.groupby("plan_id")["monthly_charges_inr_clean"].median()
    raw_sub["monthly_charges_inr"] = raw_sub.apply(
        lambda r: plan_medians[r["plan_id"]] if pd.isna(r["monthly_charges_inr_clean"]) else r["monthly_charges_inr_clean"],
        axis=1
    )
    dates = pd.to_datetime(raw_sub["signup_date"], errors="coerce")
    raw_sub["signup_date_invalid"] = dates.isna() & (raw_sub["signup_date"] != "")
    raw_sub["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    def calc_mismatch(row):
        if row["tenure_months_imputed"] or row["monthly_charges_inr_imputed"]:
            return False
        try:
            ten = int(row["tenure_months"])
            chg = float(row["monthly_charges_inr"])
            bill = float(row["total_billed_inr"])
            return abs(bill - ten * chg) > 1e-2
        except:
            return True
    raw_sub["billing_mismatch"] = raw_sub.apply(calc_mismatch, axis=1)

    for col in ["retention_offer_declined", "churned"]:
        raw_sub[col] = raw_sub[col].astype(int)

    cols_to_keep = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
        "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed",
        "billing_mismatch", "signup_date_invalid"
    ]
    raw_sub = raw_sub.sort_values(by="subscriber_id").reset_index(drop=True)
    clean_df = raw_sub[cols_to_keep]
    return clean_df, rejected_subs_log, exact_dups_dropped, stale_dups_dropped

def run_pipeline():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    clean_df, rejected_subs, exact_dup_c, stale_dup_c = clean_subscribers_workflow()
    clean_df.to_csv("data/clean/subscribers.csv", index=False)
    clean_sub_ids = set(clean_df["subscriber_id"].tolist())
    rejected_rows = []
    for r in rejected_subs:
        rejected_rows.append({"entity": r[0], "record_id": r[1], "reason": r[2]})

    api = MockTicketAPI()
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}
    all_tickets = []
    page = 1
    while True:
        res = api.get(page=page, per_page=100, headers=headers)
        if not res.ok:
            break
        data = res.json()
        if not data:
            break
        all_tickets.extend(data)
        page += 1

    seen_tids = set()
    unique_tickets = []
    for t in all_tickets:
        if t["ticket_id"] not in seen_tids:
            seen_tids.add(t["ticket_id"])
            unique_tickets.append(t)

    tickets_clean = []
    rejected_t_count = 0
    for t in unique_tickets:
        if t["subscriber_id"] not in clean_sub_ids:
            rejected_rows.append({"entity": "ticket", "record_id": t["ticket_id"], "reason": "orphan_subscriber"})
            rejected_t_count += 1
        else:
            tickets_clean.append(t)
    tickets_clean_df = pd.DataFrame(tickets_clean).sort_values("ticket_id").reset_index(drop=True)
    tickets_clean_df.to_csv("data/clean/tickets.csv", index=False)

    usage_df = pd.read_csv("data/monthly_usage.csv", dtype=str)
    usage_clean = []
    rejected_u_count = 0
    for idx, row in usage_df.iterrows():
        if row["subscriber_id"] not in clean_sub_ids:
            rejected_rows.append({"entity": "monthly_usage", "record_id": f"{row['subscriber_id']}|{row['month']}", "reason": "orphan_subscriber"})
            rejected_u_count += 1
        else:
            usage_clean.append(row)
    usage_clean_df = pd.DataFrame(usage_clean).reset_index(drop=True)
    usage_clean_df.to_csv("data/clean/monthly_usage.csv", index=False)
    pd.DataFrame(rejected_rows)[["entity", "record_id", "reason"]].to_csv("outputs/rejected_rows.csv", index=False)

    def get_sha256(filepath):
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            h.update(f.read())
        return h.hexdigest()

    hash1 = get_sha256("data/clean/subscribers.csv")
    clean_df2, _, _, _ = clean_subscribers_workflow()
    clean_df2.to_csv("data/clean/subscribers.csv", index=False)
    hash2 = get_sha256("data/clean/subscribers.csv")
    assert hash1 == hash2, "SHA-256 signatures do not match!"

    clean_log = {
        "exact_duplicates_dropped": int(exact_dup_c),
        "stale_key_duplicates_dropped": int(stale_dup_c),
        "rejected_subscribers": len(rejected_subs),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": len(clean_df),
        "tickets_out": len(tickets_clean_df),
        "usage_rows_out": len(usage_clean_df),
        "rejected_tickets": rejected_t_count,
        "rejected_usage_rows": rejected_u_count,
        "sha256_run1": hash1,
        "sha256_run2": hash2
    }
    with open("outputs/clean_log.json", "w") as f:
        json.dump(clean_log, f, indent=2)

    validation_rows = []
    raw_data = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False).to_dict(orient="records")
    violations_raw = []
    rows_with_any_violation_raw = 0
    for record in raw_data:
        v = validate_record(record, SCHEMA)
        if v:
            rows_with_any_violation_raw += 1
            violations_raw.extend(v)
    from collections import Counter
    counts_raw = Counter(violations_raw)
    for (field, rule), cnt in sorted(counts_raw.items()):
        validation_rows.append({"stage": "raw", "field": field, "rule": rule, "violations": cnt})
    validation_rows.append({"stage": "raw", "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any_violation_raw})

    clean_data = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False).to_dict(orient="records")
    violations_clean = []
    rows_with_any_violation_clean = 0
    for record in clean_data:
        v = validate_record(record, SCHEMA)
        if v:
            rows_with_any_violation_clean += 1
            violations_clean.extend(v)
    counts_clean = Counter(violations_clean)
    for (field, rule), cnt in sorted(counts_clean.items()):
        validation_rows.append({"stage": "clean", "field": field, "rule": rule, "violations": cnt})
    validation_rows.append({"stage": "clean", "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any_violation_clean})

    pd.DataFrame(validation_rows).to_csv("outputs/validation_report.csv", index=False)
    display(pd.DataFrame(validation_rows))

    valid_raw_charges_subs = clean_df[~clean_df["monthly_charges_inr_imputed"]].copy()
    valid_raw_charges_subs = valid_raw_charges_subs.sort_values("subscriber_id").reset_index(drop=True)
    n = len(valid_raw_charges_subs)
    rng_exp = random.Random(7)
    sample_indices = rng_exp.sample(range(n), 200)
    targets = valid_raw_charges_subs.loc[sample_indices, ["subscriber_id", "monthly_charges_inr", "plan_id"]].copy()
    remaining = valid_raw_charges_subs.drop(sample_indices)
    global_mean = remaining["monthly_charges_inr"].mean()
    mae_mean = np.abs(targets["monthly_charges_inr"] - global_mean).mean()
    global_median = remaining["monthly_charges_inr"].median()
    mae_median = np.abs(targets["monthly_charges_inr"] - global_median).mean()
    plan_medians_exp = remaining.groupby("plan_id")["monthly_charges_inr"].median()
    mae_plan_median = targets.apply(
        lambda r: abs(r["monthly_charges_inr"] - plan_medians_exp[r["plan_id"]]),
        axis=1
    ).mean()
    imp_experiment_df = pd.DataFrame([
        {"strategy": "global_mean", "mae_inr": round(mae_mean, 2)},
        {"strategy": "global_median", "mae_inr": round(mae_median, 2)},
        {"strategy": "plan_median", "mae_inr": round(mae_plan_median, 2)}
    ])
    imp_experiment_df.to_csv("outputs/imputation_experiment.csv", index=False)
    print("Cleaning pipeline complete.")

if __name__ == '__main__':
    run_pipeline()