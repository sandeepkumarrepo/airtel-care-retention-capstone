import pandas as pd
import json
import os

def build_queues():
    extractions = pd.read_csv("outputs/extraction_results.csv")
    accepted = extractions[extractions["status"] == "accepted"].copy()

    # Load subscriber_id and created_at from original clean tickets
    tickets_df = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    accepted = accepted.merge(tickets_df, on="ticket_id", how="inner")

    # Load subscriber risk bands and probabilities
    scores_df = pd.read_csv("outputs/churn_scores.csv")
    accepted = accepted.merge(scores_df, on="subscriber_id", how="inner")

    urg_map = {"urgent": 0, "normal": 1, "low": 2}
    accepted["urg_rank"] = accepted["urgency"].map(urg_map)
    risk_map = {"High": 0, "Medium": 1, "Low": 2}
    accepted["risk_rank"] = accepted["risk_band"].map(risk_map)

    features = pd.read_csv("outputs/subscriber_features.csv")
    base_churn = float(features["churned"].mean())
    urg_queue = accepted.sort_values(by=["urg_rank", "created_at", "ticket_id"], ascending=[True, True, True]).head(25).copy()
    risk_queue = accepted.sort_values(by=["urg_rank", "risk_rank", "created_at", "ticket_id"], ascending=[True, True, True, True]).head(25).copy()

    out_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_queue[out_cols].to_csv("outputs/priority_queue.csv", index=False)

    def get_stats(df):
        subs = df["subscriber_id"].unique()
        sub_churn = features[features["subscriber_id"].isin(subs)]["churned"].mean()
        return len(subs), float(sub_churn)

    urg_n, urg_cr = get_stats(urg_queue)
    risk_n, risk_cr = get_stats(risk_queue)
    urg_low_count = int((urg_queue["risk_band"] == "Low").sum())

    eval_dict = {
        "base_churn_rate": round(base_churn, 4),
        "urgency_only_distinct_subscribers": urg_n,
        "urgency_only_churn_rate": round(urg_cr, 4),
        "risk_aware_distinct_subscribers": risk_n,
        "risk_aware_churn_rate": round(risk_cr, 4),
        "risk_aware_lift": round(risk_cr / base_churn, 2),
        "urgency_only_low_band_tickets": urg_low_count
    }
    with open("outputs/queue_evaluation.json", "w") as f:
        json.dump(eval_dict, f, indent=2)
    print("E5 Priority Queues processed successfully.")

if __name__ == '__main__':
    build_queues()