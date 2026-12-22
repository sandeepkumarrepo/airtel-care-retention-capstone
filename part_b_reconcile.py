# SQL Rounds half-up (away from zero) whereas Python/pandas rounds half-even.
# Because of this, floating point metrics might drift on exact halves by 0.01,
# requiring a 0.01 threshold allowance during programmatic validation.

import sqlite3
import pandas as pd
import numpy as np
import duckdb
import time

def reconcile_all():
    con = sqlite3.connect("data/care.db")

    # Load cleaned DataFrames directly for comparison
    plans = pd.read_csv("data/plans.csv")
    subs = pd.read_csv("data/clean/subscribers.csv")
    subs_db = subs.copy()
    subs_db["autopay"] = subs_db["autopay"].map({"Yes": 1, "No": 0})

    agents = pd.read_csv("data/agents.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    reconciliation_results = []
    performance_results = []

    def is_close(df1, df2, numeric_cols):
        if len(df1) != len(df2):
            return False
        for col in df1.columns:
            if col in numeric_cols:
                # Compare with atol=0.01 + 1e-9 tolerance as specified
                diff = np.abs(df1[col].astype(float).values - df2[col].astype(float).values)
                if not np.all(diff <= 0.01 + 1e-9):
                    return False
            else:
                if not np.array_equal(df1[col].astype(str).values, df2[col].astype(str).values):
                    return False
        return True

    # q01 unpaged count check
    unpaged_q01 = subs_db[
        subs_db["city"].isin(["Delhi", "Pune"]) &
        (subs_db["monthly_charges_inr"] >= 600) &
        (subs_db["monthly_charges_inr"] <= 900) &
        subs_db["name"].str.startswith("A")
    ]
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write(str(len(unpaged_q01)))

    # 1. q02 reconcile
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    # pandas logic
    pd_q02 = plans.merge(subs_db, on="plan_id", how="inner")
    pd_q02_summary = pd_q02.groupby("plan_id").agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_rate_pct=("churned", lambda x: (x.sum() * 100.0) / len(x))
    ).reset_index().sort_values("plan_id").reset_index(drop=True)

    match_q02 = is_close(sql_q02, pd_q02_summary, ["subscribers", "avg_charges_inr", "churn_rate_pct"])
    reconciliation_results.append({"query": "q02", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02_summary), "match": str(match_q02).lower()})

    # 2. q03 reconcile
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    pd_q03 = plans.merge(subs_db, on="plan_id", how="left")
    pd_q03_summary = pd_q03.groupby(["plan_id", "plan_name"]).agg(
        subscribers=("subscriber_id", lambda x: x.notna().sum())
    ).reset_index().sort_values("plan_id").reset_index(drop=True)

    match_q03 = is_close(sql_q03, pd_q03_summary, ["subscribers"])
    reconciliation_results.append({"query": "q03", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03_summary), "match": str(match_q03).lower()})

    # 3. q05 reconcile
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    billing_set = set(tickets[tickets["category"] == "billing"]["subscriber_id"])
    router_set = set(tickets[tickets["category"] == "router"]["subscriber_id"])

    pd_q05_summary = pd.DataFrame([{
        "n_union_all": len(tickets[tickets["category"] == "billing"]["subscriber_id"].unique()) + len(tickets[tickets["category"] == "router"]["subscriber_id"].unique()),
        "n_union": len(billing_set.union(router_set)),
        "n_intersect": len(billing_set.intersection(router_set)),
        "n_billing_only": len(billing_set.difference(router_set))
    }])

    match_q05 = is_close(sql_q05, pd_q05_summary, ["n_union_all", "n_union", "n_intersect", "n_billing_only"])
    reconciliation_results.append({"query": "q05", "engine": "pandas", "rows_sql": len(sql_q05), "rows_other": len(pd_q05_summary), "match": str(match_q05).lower()})

    # 4. q07 reconcile (pandas)
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    pd_q07_full = subs_db.copy()
    pd_q07_full["city_avg_charges_inr"] = pd_q07_full.groupby("city")["monthly_charges_inr"].transform("mean")

    pd_q07_full = pd_q07_full.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]).reset_index(drop=True)
    pd_q07_full["row_num"] = pd_q07_full.groupby("city").cumcount() + 1

    # rank
    pd_q07_full["rnk"] = pd_q07_full.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    # dense rank
    pd_q07_full["dense_rnk"] = pd_q07_full.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)

    pd_q07_summary = pd_q07_full[pd_q07_full["row_num"] <= 3][["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"]].reset_index(drop=True)
    match_q07_pd = is_close(sql_q07, pd_q07_summary, ["monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"])
    reconciliation_results.append({"query": "q07", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07_summary), "match": str(match_q07_pd).lower()})

    # 5. q07 reconcile (DuckDB)
    db_con = duckdb.connect()
    db_con.register("subscribers", subs_db)
    duck_q07 = db_con.sql("""
        WITH city_charges AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
        FROM city_charges
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
    """).df()

    match_q07_duck = is_close(sql_q07, duck_q07, ["monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"])
    reconciliation_results.append({"query": "q07", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(duck_q07), "match": str(match_q07_duck).lower()})

    # 6. q08 reconcile
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")
    pd_usage_wide = usage.pivot(index="subscriber_id", columns="month", values="data_gb").reset_index()
    pd_q08_summary = pd.DataFrame({
        "subscriber_id": pd_usage_wide["subscriber_id"],
        "usage_oct_gb": pd_usage_wide["2026-10"],
        "usage_sep_gb": pd_usage_wide["2026-09"],
        "usage_change_pct": np.round(((pd_usage_wide["2026-10"] - pd_usage_wide["2026-09"]) * 100.0) / pd_usage_wide["2026-09"], 2),
        "usage_3m_avg_gb": np.round((pd_usage_wide["2026-10"] + pd_usage_wide["2026-09"] + pd_usage_wide["2026-08"]) / 3.0, 2)
    }).sort_values("subscriber_id").reset_index(drop=True)

    match_q08 = is_close(sql_q08, pd_q08_summary, ["usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"])
    reconciliation_results.append({"query": "q08", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08_summary), "match": str(match_q08).lower()})

    pd.DataFrame(reconciliation_results).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # 7. Timings benchmarks
    # SQLite Timing q07
    t0 = time.time()
    for _ in range(5):
        con.execute("""
            WITH city_charges AS (
                SELECT city, subscriber_id, monthly_charges_inr,
                    ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                    RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                    DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                    AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
                FROM subscribers
            )
            SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
            FROM city_charges WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
        """).fetchall()
    t_sql_q07 = (time.time() - t0) / 5.0

    # SQLite Timing q08
    t0 = time.time()
    for _ in range(5):
        con.execute("""
            WITH usage_wide AS (
                SELECT subscriber_id,
                    MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
                    MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
                    MAX(CASE WHEN month = '2026-08' THEN data_gb END) AS usage_aug_gb
                FROM monthly_usage GROUP BY subscriber_id
            )
            SELECT subscriber_id, usage_oct_gb, usage_sep_gb,
                ROUND(((usage_oct_gb - usage_sep_gb) * 100.0) / usage_sep_gb, 2) AS usage_change_pct,
                ROUND((usage_oct_gb + usage_sep_gb + usage_aug_gb) / 3.0, 2) AS usage_3m_avg_gb
            FROM usage_wide ORDER BY subscriber_id ASC
        """).fetchall()
    t_sql_q08 = (time.time() - t0) / 5.0

    # Pandas Timing q07
    t0 = time.time()
    for _ in range(5):
        df_copy = subs_db.copy()
        df_copy["city_avg_charges_inr"] = df_copy.groupby("city")["monthly_charges_inr"].transform("mean")
        df_copy = df_copy.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
        df_copy["row_num"] = df_copy.groupby("city").cumcount() + 1
        df_copy["rnk"] = df_copy.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
        df_copy["dense_rnk"] = df_copy.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
        pd_res_q07 = df_copy[df_copy["row_num"] <= 3]
    t_pd_q07 = (time.time() - t0) / 5.0

    # Pandas Timing q08
    t0 = time.time()
    for _ in range(5):
        pd_usage_wide = usage.pivot(index="subscriber_id", columns="month", values="data_gb").reset_index()
        pd_res_q08 = pd.DataFrame({
            "subscriber_id": pd_usage_wide["subscriber_id"],
            "usage_oct_gb": pd_usage_wide["2026-10"],
            "usage_sep_gb": pd_usage_wide["2026-09"],
            "usage_change_pct": np.round(((pd_usage_wide["2026-10"] - pd_usage_wide["2026-09"]) * 100.0) / pd_usage_wide["2026-09"], 2),
            "usage_3m_avg_gb": np.round((pd_usage_wide["2026-10"] + pd_usage_wide["2026-09"] + pd_usage_wide["2026-08"]) / 3.0, 2)
        })
    t_pd_q08 = (time.time() - t0) / 5.0

    # DuckDB Timing q07
    t0 = time.time()
    for _ in range(5):
        db_con.sql("""
            WITH city_charges AS (
                SELECT city, subscriber_id, monthly_charges_inr,
                    ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                    RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                    DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                    AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
                FROM subscribers
            )
            SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk, city_avg_charges_inr
            FROM city_charges WHERE row_num <= 3 ORDER BY city ASC, row_num ASC
        """).df()
    t_duck_q07 = (time.time() - t0) / 5.0

    # DuckDB Timing q08
    db_con.register("monthly_usage", usage)
    t0 = time.time()
    for _ in range(5):
        db_con.sql("""
            WITH usage_wide AS (
                SELECT subscriber_id,
                    MAX(CASE WHEN month = '2026-10' THEN data_gb END) AS usage_oct_gb,
                    MAX(CASE WHEN month = '2026-09' THEN data_gb END) AS usage_sep_gb,
                    MAX(CASE WHEN month = '2026-08' THEN data_gb END) AS usage_aug_gb
                FROM monthly_usage GROUP BY subscriber_id
            )
            SELECT subscriber_id, usage_oct_gb, usage_sep_gb,
                ROUND(((usage_oct_gb - usage_sep_gb) * 100.0) / usage_sep_gb, 2) AS usage_change_pct,
                ROUND((usage_oct_gb + usage_sep_gb + usage_aug_gb) / 3.0, 2) AS usage_3m_avg_gb
            FROM usage_wide ORDER BY subscriber_id ASC
        """).df()
    t_duck_q08 = (time.time() - t0) / 5.0

    performance_results = [
        {"engine": "sqlite", "query": "q07", "seconds": t_sql_q07},
        {"engine": "pandas", "query": "q07", "seconds": t_pd_q07},
        {"engine": "duckdb", "query": "q07", "seconds": t_duck_q07},
        {"engine": "sqlite", "query": "q08", "seconds": t_sql_q08},
        {"engine": "pandas", "query": "q08", "seconds": t_pd_q08},
        {"engine": "duckdb", "query": "q08", "seconds": t_duck_q08}
    ]
    pd.DataFrame(performance_results).to_csv("outputs/engine_comparison.csv", index=False)
    con.close()

if __name__ == '__main__':
    reconcile_all()
