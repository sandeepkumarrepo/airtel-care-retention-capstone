import sqlite3
import pandas as pd
import os

def build_database():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    cur = con.cursor()

    # Drop tables if they exist
    cur.execute("DROP TABLE IF EXISTS monthly_usage;")
    cur.execute("DROP TABLE IF EXISTS tickets;")
    cur.execute("DROP TABLE IF EXISTS subscribers;")
    cur.execute("DROP TABLE IF EXISTS agents;")
    cur.execute("DROP TABLE IF EXISTS plans;")

    # 1. Create tables
    cur.execute("""
    CREATE TABLE plans (
        plan_id TEXT PRIMARY KEY,
        plan_name TEXT NOT NULL UNIQUE,
        line TEXT NOT NULL,
        monthly_price_inr REAL NOT NULL,
        data_cap_gb INTEGER NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE subscribers (
        subscriber_id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        phone TEXT NOT NULL UNIQUE,
        city TEXT NOT NULL,
        plan_id TEXT NOT NULL REFERENCES plans(plan_id),
        contract TEXT NOT NULL,
        tenure_months INTEGER NOT NULL,
        monthly_charges_inr REAL NOT NULL,
        support_calls_30d INTEGER NOT NULL DEFAULT 0,
        autopay INTEGER NOT NULL,
        signup_date TEXT,
        last_updated TEXT NOT NULL,
        cancellation_reason TEXT,
        retention_offer_declined INTEGER NOT NULL,
        churned INTEGER NOT NULL,
        country TEXT NOT NULL DEFAULT 'India'
    );
    """)

    cur.execute("""
    CREATE TABLE agents (
        agent_id TEXT PRIMARY KEY,
        agent_name TEXT NOT NULL,
        city TEXT NOT NULL,
        hours_before REAL NOT NULL,
        hours_after REAL NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE tickets (
        ticket_id TEXT PRIMARY KEY,
        subscriber_id TEXT NOT NULL REFERENCES subscribers(subscriber_id),
        created_at TEXT NOT NULL,
        category TEXT NOT NULL,
        channel TEXT NOT NULL,
        priority TEXT NOT NULL,
        city TEXT NOT NULL,
        agent_id TEXT NOT NULL REFERENCES agents(agent_id),
        resolution_hours REAL,
        text TEXT NOT NULL
    );
    """)

    cur.execute("""
    CREATE TABLE monthly_usage (
        subscriber_id TEXT NOT NULL REFERENCES subscribers(subscriber_id),
        month TEXT NOT NULL,
        data_gb REAL NOT NULL,
        PRIMARY KEY (subscriber_id, month)
    );
    """)

    # 2. Load clean datasets
    plans = pd.read_csv("data/plans.csv")
    plans.to_sql("plans", con, if_exists="append", index=False)

    subs = pd.read_csv("data/clean/subscribers.csv")
    raw_subs = pd.read_csv("data/raw_subscribers.csv", dtype=str)

    # Map the clean subs to raw 'last_updated' to satisfy database NOT NULL constraint
    raw_lut = raw_subs.drop_duplicates(subset=["subscriber_id"]).set_index("subscriber_id")["last_updated"].to_dict()
    subs["last_updated"] = subs["subscriber_id"].map(raw_lut).fillna("2026-10-31")

    subs_db = subs[[
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
        "signup_date", "cancellation_reason", "retention_offer_declined", "churned", "last_updated"
    ]].copy()
    subs_db["autopay"] = subs_db["autopay"].map({"Yes": 1, "No": 0})
    subs_db.to_sql("subscribers", con, if_exists="append", index=False)

    agents = pd.read_csv("data/agents.csv")
    agents.to_sql("agents", con, if_exists="append", index=False)

    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets.to_sql("tickets", con, if_exists="append", index=False)

    usage = pd.read_csv("data/clean/monthly_usage.csv")
    usage.to_sql("monthly_usage", con, if_exists="append", index=False)

    # Write outputs/db_counts.csv
    counts = []
    for tbl in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]:
        r = cur.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
        counts.append({"table": tbl, "rows": r})
    pd.DataFrame(counts).to_csv("outputs/db_counts.csv", index=False)

    # 3. Prove constraint tests
    tests = []

    def run_constraint_test(name, sql, params=()):
        try:
            cur.execute("SAVEPOINT sp;")
            cur.execute(sql, params)
            cur.execute("RELEASE sp;")
            tests.append({"test": name, "raised": "false", "message": "No error raised"})
        except sqlite3.IntegrityError as e:
            cur.execute("ROLLBACK TO sp;")
            tests.append({"test": name, "raised": "true", "message": str(e)})

    run_constraint_test("fk_unknown_plan", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S9999', 'Test Sub', '9999999990', 'Delhi', 'P99', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0)
    """)

    run_constraint_test("pk_duplicate", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S0001', 'Test Dup', '9999999991', 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0)
    """)

    existing_phone = subs_db.iloc[0]["phone"]
    run_constraint_test("unique_phone", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S9998', 'Test Unique Phone', ?, 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0)
    """, (existing_phone,))

    run_constraint_test("not_null_name", """
        INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
        VALUES ('S9997', NULL, '9999999992', 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0)
    """)

    run_constraint_test("fk_unknown_subscriber", """
        INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, city, agent_id, text)
        VALUES ('T9999', 'S9999', '2026-08-02T08:00:00', 'billing', 'call', 'High', 'Delhi', 'A01', 'test')
    """)

    try:
        cur.execute("SAVEPOINT sp_def;")
        cur.execute("""
            INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, monthly_charges_inr, last_updated, autopay, retention_offer_declined, churned)
            VALUES ('S9996', 'Test Defaults', '9999999993', 'Delhi', 'P01', 'month-to-month', 12, 500, '2026-10-31', 0, 0, 0)
        """)
        res = cur.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='S9996'").fetchone()
        cur.execute("ROLLBACK TO sp_def;")
        tests.append({"test": "defaults", "raised": "false", "message": f"country={res[0]};support_calls_30d={res[1]}"})
    except Exception as e:
        tests.append({"test": "defaults", "raised": "true", "message": str(e)})

    pd.DataFrame(tests)[["test", "raised", "message"]].to_csv("outputs/constraint_tests.csv", index=False)
    con.commit()
    con.close()

build_database()

# Display outputs to confirm constraints worked and table row counts are correct
display(pd.read_csv("outputs/db_counts.csv"))
display(pd.read_csv("outputs/constraint_tests.csv"))