import pandas as pd
import json
import os
from mock_llm import mock_extract
import contract

def extract(ticket_id, text, max_attempts):
    feedback = ""
    last_failure_reason = ""
    for attempt in range(1, max_attempts + 1):
        prompt = contract.build_prompt(text, feedback)
        raw_reply = mock_extract(prompt, ticket_id, attempt)
        try:
            parsed_data = contract.parse(raw_reply)
        except Exception as e:
            feedback = f"Your previous response was invalid: parse error ({str(e)})"
            last_failure_reason = "parse"
            continue
        problems = contract.check(parsed_data)
        if problems:
            prob_desc = "; ".join(problems)
            feedback = f"Your previous response was invalid: {prob_desc}"
            last_failure_reason = "validation"
            continue
        return {"status": "accepted", "attempts": attempt, "failure_reason": "", "parsed": parsed_data}
    return {"status": "rejected", "attempts": max_attempts, "failure_reason": last_failure_reason, "parsed": None}

def run_measurement():
    tickets_df = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).copy()
    tickets_df["cleaned_text"] = tickets_df["text"].apply(contract.clean_for_prompt)
    chars_before = int(tickets_df["text"].str.len().sum())
    chars_after = int(tickets_df["cleaned_text"].str.len().sum())
    reduction_pct = round(((chars_before - chars_after) * 100.0) / chars_before, 2)
    with open("outputs/prompt_cleaning.json", "w") as f:
        json.dump({"chars_before": chars_before, "chars_after": chars_after, "reduction_pct": reduction_pct}, f, indent=2)
    tradeoffs = []
    for m_att in [1, 2, 3]:
        total_calls = 0
        total_prompt_chars = 0
        accepted_count = 0
        rejected_count = 0
        results_for_att = []
        for _, row in tickets_df.iterrows():
            tid = row["ticket_id"]
            txt = row["cleaned_text"]
            outcome = extract(tid, txt, m_att)
            fb = ""
            for att in range(1, outcome["attempts"] + 1):
                p_str = contract.build_prompt(txt, fb)
                total_prompt_chars += len(p_str)
                if att < outcome["attempts"]:
                    raw_reply = mock_extract(p_str, tid, att)
                    try:
                        res = contract.parse(raw_reply)
                        problems = contract.check(res)
                        fb = f"Your previous response was invalid: {'; '.join(problems)}"
                    except Exception as e:
                        fb = f"Your previous response was invalid: parse error ({str(e)})"
            total_calls += outcome["attempts"]
            if outcome["status"] == "accepted":
                accepted_count += 1
                results_for_att.append({
                    "ticket_id": tid, "status": "accepted", "attempts": outcome["attempts"],
                    "failure_reason": "", "issue_type": outcome["parsed"]["issue_type"], "urgency": outcome["parsed"]["urgency"]
                })
            else:
                rejected_count += 1
                results_for_att.append({
                    "ticket_id": tid, "status": "rejected", "attempts": outcome["attempts"],
                    "failure_reason": outcome["failure_reason"], "issue_type": "", "urgency": ""
                })
        mean_attempts = round(total_calls / 300.0, 4)
        tradeoffs.append({
            "max_attempts": m_att, "accepted": accepted_count, "rejected": rejected_count,
            "mean_attempts": mean_attempts, "prompt_chars": total_prompt_chars
        })
        if m_att == 2:
            res_df = pd.DataFrame(results_for_att)
            res_df.to_csv("outputs/extraction_results.csv", index=False)
            category_mapping = {
                "billing": "billing", "router": "technical", "roaming": "technical",
                "sim": "technical", "cancellation": "cancellation", "other": "other"
            }
            acc_results = [r for r in results_for_att if r["status"] == "accepted"]
            agreement_cnt = 0
            for r in acc_results:
                orig_cat = tickets_df[tickets_df["ticket_id"] == r["ticket_id"]].iloc[0]["category"]
                mapped = category_mapping[orig_cat]
                if r["issue_type"] == mapped:
                    agreement_cnt += 1
            issue_type_agreement = round(agreement_cnt / len(acc_results), 4)
            with open("outputs/extraction_quality.json", "w") as f:
                json.dump({"accepted": len(acc_results), "issue_type_agreement": issue_type_agreement}, f, indent=2)
    pd.DataFrame(tradeoffs).to_csv("outputs/extraction_tradeoff.csv", index=False)

if __name__ == '__main__':
    run_measurement()