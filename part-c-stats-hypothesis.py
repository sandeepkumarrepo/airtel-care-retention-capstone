import numpy as np
import pandas as pd
import scipy.stats as stats
import json
import os

def run_part_c_stats():
    os.makedirs("outputs", exist_ok=True)

    # Read clean tickets
    tickets_df = pd.read_csv("data/clean/tickets.csv")
    closed_tickets = tickets_df[tickets_df["resolution_hours"].notna()].copy()
    res_hours = closed_tickets["resolution_hours"].values

    # 1. Descriptives
    n = len(res_hours)
    mean_val = np.mean(res_hours)
    median_val = np.median(res_hours)
    std_sample = np.std(res_hours, ddof=1)
    std_pop = np.std(res_hours, ddof=0)
    skew_val = pd.Series(res_hours).skew()
    q1 = np.percentile(res_hours, 25)
    q3 = np.percentile(res_hours, 75)

    desc_df = pd.DataFrame([
        {"metric": "n", "value": float(n)},
        {"metric": "mean", "value": round(mean_val, 2)},
        {"metric": "median", "value": round(median_val, 2)},
        {"metric": "std_sample", "value": round(std_sample, 2)},
        {"metric": "std_population", "value": round(std_pop, 2)},
        {"metric": "skew", "value": round(skew_val, 2)},
        {"metric": "q1", "value": round(q1, 2)},
        {"metric": "q3", "value": round(q3, 2)}
    ])
    desc_df.to_csv("outputs/descriptives.csv", index=False)

    # Outliers
    iqr = q3 - q1
    out_1_0 = np.sum(res_hours > (q3 + 1.0 * iqr))
    out_1_5 = np.sum(res_hours > (q3 + 1.5 * iqr))
    out_3_0 = np.sum(res_hours > (q3 + 3.0 * iqr))

    # z-score standard pop std
    z_scores = np.abs((res_hours - mean_val) / std_pop)
    out_z3 = np.sum(z_scores > 3)

    out_df = pd.DataFrame([
        {"method": "IQR", "parameter": "1.0", "count": int(out_1_0)},
        {"method": "IQR", "parameter": "1.5", "count": int(out_1_5)},
        {"method": "IQR", "parameter": "3.0", "count": int(out_3_0)},
        {"method": "z-score", "parameter": "3", "count": int(out_z3)}
    ])
    out_df.to_csv("outputs/outliers.csv", index=False)

    # 2. Sampling and Central Limit Theorem
    # srs
    srs_sample = closed_tickets.sample(400, random_state=7)
    # stratified
    stratified_sample = closed_tickets.groupby("city", group_keys=False).sample(frac=400/len(closed_tickets), random_state=7)
    # convenience
    convenience_sample = closed_tickets.sort_values(["city", "ticket_id"]).head(400)

    pop_city_shares = closed_tickets["city"].value_counts(normalize=True).to_dict()

    sampling_rows = []
    for name, samp in [("srs", srs_sample), ("stratified", stratified_sample), ("convenience", convenience_sample)]:
        samp_mean = samp["resolution_hours"].mean()
        mean_error = abs(samp_mean - mean_val)

        samp_city_shares = samp["city"].value_counts(normalize=True).to_dict()
        tvd = 0.0
        for c in set(pop_city_shares.keys()).union(samp_city_shares.keys()):
            tvd += abs(pop_city_shares.get(c, 0.0) - samp_city_shares.get(c, 0.0))
        tvd = 0.5 * tvd
        sampling_rows.append({"method": name, "n": len(samp), "mean_error": round(mean_error, 4), "city_tvd": round(tvd, 4)})

    pd.DataFrame(sampling_rows).to_csv("outputs/sampling.csv", index=False)

    # CLT Simulation
    rng = np.random.default_rng(42)
    sample_means = []
    for _ in range(500):
        samp_vals = rng.choice(res_hours, size=50, replace=True)
        sample_means.append(np.mean(samp_vals))

    empirical_sd_of_means = np.std(sample_means, ddof=1)
    theoretical_se = std_pop / np.sqrt(50)
    ratio = empirical_sd_of_means / theoretical_se
    skew_of_means = pd.Series(sample_means).skew()

    clt_dict = {
        "empirical_sd_of_means": round(empirical_sd_of_means, 4),
        "theoretical_se": round(theoretical_se, 4),
        "ratio": round(ratio, 4),
        "skew_of_means": round(skew_of_means, 4),
        "skew_of_population": round(skew_val, 4)
    }
    with open("outputs/clt.json", "w") as f:
        json.dump(clt_dict, f, indent=2)

    # 3. Hypothesis Testing
    tests = []

    # T1: One-Sample t-test
    # H0: mean = 24
    t_stat_t1 = (mean_val - 24) / (std_sample / np.sqrt(n))
    df_t1 = n - 1
    p_val_t1 = 2 * (1 - stats.t.cdf(abs(t_stat_t1), df_t1))
    decision_t1 = "reject_H0" if p_val_t1 < 0.05 else "fail_to_reject_H0"
    tests.append({"test_id": "T1", "description": "One-sample t-test: mean resolution time is 24 hours", "statistic": round(t_stat_t1, 4), "df": int(df_t1), "p_value": float(p_val_t1), "decision": decision_t1})

    # T2: Two-Sample t-test (Weekday vs Weekend)
    closed_tickets["created_dt"] = pd.to_datetime(closed_tickets["created_at"])
    closed_tickets["day_of_week"] = closed_tickets["created_dt"].dt.dayofweek
    weekday_res = closed_tickets[closed_tickets["day_of_week"].isin([0, 1, 2, 3, 4])]["resolution_hours"].values
    weekend_res = closed_tickets[closed_tickets["day_of_week"].isin([5, 6])]["resolution_hours"].values

    n1, n2 = len(weekday_res), len(weekend_res)
    m1, m2 = np.mean(weekday_res), np.mean(weekend_res)
    v1, v2 = np.var(weekday_res, ddof=1), np.var(weekend_res, ddof=1)

    t_stat_t2 = (m1 - m2) / np.sqrt(v1/n1 + v2/n2)
    df_t2 = n1 + n2 - 2
    p_val_t2 = 2 * (1 - stats.t.cdf(abs(t_stat_t2), df_t2))
    decision_t2 = "reject_H0" if p_val_t2 < 0.05 else "fail_to_reject_H0"
    tests.append({"test_id": "T2", "description": "Two-sample t-test: equal weekday vs weekend resolution times", "statistic": round(t_stat_t2, 4), "df": int(df_t2), "p_value": float(p_val_t2), "decision": decision_t2})

    # T3: Paired t-test
    agents_df = pd.read_csv("data/agents.csv")
    diff_agents = agents_df["hours_before"].values - agents_df["hours_after"].values
    n_a = len(diff_agents)
    mean_diff = np.mean(diff_agents)
    std_diff = np.std(diff_agents, ddof=1)
    t_stat_t3 = mean_diff / (std_diff / np.sqrt(n_a))
    df_t3 = n_a - 1
    p_val_t3 = 2 * (1 - stats.t.cdf(abs(t_stat_t3), df_t3))
    decision_t3 = "reject_H0" if p_val_t3 < 0.05 else "fail_to_reject_H0"
    tests.append({"test_id": "T3", "description": "Paired t-test: agent hours before vs after", "statistic": round(t_stat_t3, 4), "df": int(df_t3), "p_value": float(p_val_t3), "decision": decision_t3})

    # T4: One-way ANOVA for Metro Cities
    metro_cities = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
    groups = [closed_tickets[closed_tickets["city"] == c]["resolution_hours"].values for c in metro_cities]
    f_stat, p_val_t4 = stats.f_oneway(*groups)
    df_t4 = len(metro_cities) - 1
    decision_t4 = "reject_H0" if p_val_t4 < 0.05 else "fail_to_reject_H0"
    tests.append({"test_id": "T4", "description": "One-way ANOVA: equal mean resolution time in four metro cities", "statistic": round(f_stat, 4), "df": int(df_t4), "p_value": float(p_val_t4), "decision": decision_t4})

    # T5: Chi-square test of independence
    metro_df = closed_tickets[closed_tickets["city"].isin(metro_cities)].copy()
    contingency_table = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, p_val_t5, dof_t5, _ = stats.chi2_contingency(contingency_table)
    decision_t5 = "reject_H0" if p_val_t5 < 0.05 else "fail_to_reject_H0"
    tests.append({"test_id": "T5", "description": "Chi-square test of independence: city vs channel mix", "statistic": round(chi2_stat, 4), "df": int(dof_t5), "p_value": float(p_val_t5), "decision": decision_t5})

    pd.DataFrame(tests).to_csv("outputs/hypothesis_tests.csv", index=False)

    # 4. Confidence Intervals for Metro Cities
    ci_rows = []
    for city in metro_cities:
        city_vals = closed_tickets[closed_tickets["city"] == city]["resolution_hours"].values
        nc = len(city_vals)
        m_c = np.mean(city_vals)
        s_c = np.std(city_vals, ddof=1)
        t_crit = stats.t.ppf(0.975, nc - 1)
        margin = t_crit * (s_c / np.sqrt(nc))
        ci_rows.append({
            "city": city,
            "n": int(nc),
            "mean": round(m_c, 2),
            "ci_low": round(m_c - margin, 2),
            "ci_high": round(m_c + margin, 2)
        })
    pd.DataFrame(ci_rows).to_csv("outputs/confidence_intervals.csv", index=False)

    # Error Rates Simulation
    error_rows = []
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    for true_mean, sample_size in scenarios:
        shifted_pop = res_hours - mean_val + true_mean
        rng_err = np.random.default_rng(11)
        rejections = 0
        for _ in range(2000):
            samp = rng_err.choice(shifted_pop, size=sample_size, replace=True)
            s_mean = np.mean(samp)
            s_std = np.std(samp, ddof=1)
            t_stat = (s_mean - 24) / (s_std / np.sqrt(sample_size))
            t_crit = stats.t.ppf(0.975, sample_size - 1)
            if abs(t_stat) > t_crit:
                rejections += 1
        error_rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejections / 2000.0
        })
    pd.DataFrame(error_rows).to_csv("outputs/error_rates.csv", index=False)

run_part_c_stats()
