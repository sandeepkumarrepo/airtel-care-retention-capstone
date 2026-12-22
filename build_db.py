import os
import sqlite3
import pandas as pd

def build_database():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # Connect and enforce constraints
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON;")
    cur = con.cursor()

    # Read and run schema.sql script
    with open("schema.sql", "r", encoding="utf-8") as f:
        cur.executescript(f.read())
    con.commit()

    # Load and clean source files into database
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    # Format subscribers to match schema requirements
    subs = pd.read_csv("data/clean/subscribers.csv")
    raw_subs = pd.read_csv("data/raw_subscribers.csv", dtype=str)
    raw_lut = raw_subs.drop_duplicates(subset=["subscriber_id"]).set_index("subscriber_id")["last_updated"].to_dict()
    
    subs_db = subs[[
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned"
    ]].copy()
    subs_db["last_updated"] = subs_db["subscriber_id"].map(raw_lut).fillna("2026-10-31")
    subs_db["autopay"] = subs_db["autopay"].map({"Yes": 1, "No": 0})
    subs_db.to_sql("subscribers", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)

    # Write table row counts
    counts = []
    for tbl in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        cnt = cur.execute(f"SELECT COUNT(*) FROM {tbl};").fetchone()[0]
        counts.append({"table": tbl, "rows": cnt})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)

    # Prove Constraints Tests
    tests = []
    
    def test_constraint(test_name, sql, params=()):
        try:
            cur.execute("SAVEPOINT sp;")
            cur.execute(sql, params)
            cur.execute("RELEASE sp;")
            tests.append({"test": test_name, "raised": "false", "message": "No error raised"})
        except sqlite3.IntegrityError as e:
            cur.execute("ROLLBACK TO sp;")
            tests.append({"test": test_name, "raised": "true", "message": str(e)})

    test_constraint("fk_unknown_plan", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S9999', 'Test Sub', '9999999990', 'Delhi', 'P99', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0);
    """)

    test_constraint("pk_duplicate", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S0001', 'Test Dup', '9999999991', 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0);
    """)

    existing_phone = subs_db.iloc[0]["phone"]
    test_constraint("unique_phone", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S9998', 'Test Unique Phone', ?, 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0);
    """, (existing_phone,))

    test_constraint("not_null_name", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S9997', NULL, '9999999992', 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0);
    """)

    test_constraint("fk_unknown_subscriber", """
        INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, text)
        VALUES ('T9999', 'S9999', '2026-08-02T08:00:00', 'billing', 'call', 'High', 'Delhi', 'A01', 'test');
    """)

    # Test Default constraints
    try:
        cur.execute("SAVEPOINT sp_def;")
        cur.execute("""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
            VALUES ('S9996', 'Test Defaults', '9999999993', 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0);
        """)
        res = cur.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S9996';").fetchone()
        cur.execute("ROLLBACK TO sp_def;")
        tests.append({"test": "defaults", "raised": "false", "message": f"country={res[0]};support_calls_30d={res[1]}"})
    except Exception as e:
        tests.append({"test": "defaults", "raised": "true", "message": str(e)})

    pd.DataFrame(tests)[["test", "raised", "message"]].to_csv("outputs/constraint_tests.csv", index=False)
    con.commit()
    con.close()

if __name__ == '__main__':
    build_database()
