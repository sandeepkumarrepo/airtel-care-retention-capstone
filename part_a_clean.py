import os
import re
import hashlib
import json
import random
import pandas as pd
import numpy as np

def clean_subscribers_workflow():
    # 1. Read raw subscribers
    raw_sub = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    
    # Trim columns and collapse repeated spaces
    for col in raw_sub.columns:
        raw_sub[col] = raw_sub[col].astype(str).str.strip().apply(lambda x: re.sub(r'\s+', ' ', x))

    # 2. Turn blanks, NA, null, None into empty strings (except cancellation_reason)
    missing_placeholders = {"", "NA", "null", "None", "NaN"}
    for col in raw_sub.columns:
        if col != "cancellation_reason":
            raw_sub[col] = raw_sub[col].apply(lambda x: "" if x in missing_placeholders else x)

    # 3. Standardize fields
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

    # 4. Drop exact duplicates (keep first)
    before_exact = len(raw_sub)
    raw_sub = raw_sub.drop_duplicates(keep="first")
    exact_dups_dropped = before_exact - len(raw_sub)

    # Handle key duplicates (keep latest last_updated)
    # Tie-breaker: later in file. By sorting last_updated stably, keeping last is correct.
    before_stale = len(raw_sub)
    raw_sub["_temp_index"] = range(len(raw_sub))
    raw_sub = raw_sub.sort_values(by=["last_updated", "_temp_index"], ascending=[True, True])
    raw_sub = raw_sub.drop_duplicates(subset=["subscriber_id"], keep="last")
    stale_dups_dropped = before_stale - len(raw_sub)
    raw_sub = raw_sub.drop(columns=["_temp_index"])

    # 5. Plan validation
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

    # 6. Numeric conversions & bounds check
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

    # Track imputation flag
    raw_sub["tenure_months_imputed"] = raw_sub["tenure_months_clean"].isna()
    raw_sub["monthly_charges_inr_imputed"] = raw_sub["monthly_charges_inr_clean"].isna()
    raw_sub["support_calls_30d_imputed"] = raw_sub["support_calls_30d_clean"].isna()

    # Impute medians
    median_tenure = raw_sub["tenure_months_clean"].median()
    raw_sub["tenure_months"] = raw_sub["tenure_months_clean"].fillna(median_tenure).astype(int)

    median_calls = raw_sub["support_calls_30d_clean"].median()
    raw_sub["support_calls_30d"] = raw_sub["support_calls_30d_clean"].fillna(median_calls).astype(int)

    # Plan-based median imputation
    plan_medians = raw_sub.groupby("plan_id")["monthly_charges_inr_clean"].median()
    raw_sub["monthly_charges_inr"] = raw_sub.apply(
        lambda r: plan_medians[r["plan_id"]] if pd.isna(r["monthly_charges_inr_clean"]) else r["monthly_charges_inr_clean"],
        axis=1
    )

    # 8. signup_date
    dates = pd.to_datetime(raw_sub["signup_date"], errors="coerce")
    raw_sub["signup_date_invalid"] = dates.isna() & (raw_sub["signup_date"] != "")
    raw_sub["signup_date"] = dates.dt.strftime("%Y-%m-%d").fillna("")

    # 9. billing_mismatch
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

    # Cast integers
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

    # 11. Fetch and clean tickets
    from mock_llm import MockTicketAPI
    api = MockTicketAPI()
    # Simple token ingest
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
        
    # Keep unique tickets by ticket_id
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

    # Clean monthly usage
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

    # Double run SHA verification
    def get_sha256(filepath):
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            h.update(f.read())
        return h.hexdigest()

    hash1 = get_sha256("data/clean/subscribers.csv")
    
    # Run a second time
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

    # Imputation choice experiment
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
    print("Cleaning pipeline complete. Log and imputation experiment outputs generated.")

if __name__ == '__main__':
    run_pipeline()
