# Airtel-Style Customer Care & Retention Capstone Pipeline

This repository holds the end-to-end data processing, statistical validation, ML model training, RAG helper extraction, and Streamlit care desk application.

## Setup and Installation
```bash
# Install exact pinned dependencies
pip install -r requirements.txt
```

## How to Run
Execute each command sequentially from your terminal/repository root to reconstruct the complete workflow:

1. **Generate Synthetic Data**:
   ```bash
   python generate_data.py
   ```

2 **mock llm**:
   ```bash
   python mock_llm.py
   ```

3. **Mock API Data**:
   ```bash
   python mock_api.py
   ```


3. **Ingest Raw Ticket API Records**:
   ```bash
   python part_a_ingest.py
   ```

4. **Check Schema**:
   ```bash
   python schema_check.py
   ```


5. **Clean Subscriber Base & Run Imputation Experiments**:
   ```bash
   python part_a_clean.py
   ```

6. **Load Cleaned Datasets & Build Care Database**:
  
```bash
   python build_db.py
   ```

7. **Execute SQLite Analytical Queries**:
   ```bash
   python run_queries.py
   ```

8. **Run SQL vs Pandas/DuckDB Reconciliation**:
   ```bash
   python part_b_reconcile.py
   ```

9. **Execute Descriptive Stats & Hypothesis Testing for Task 1 to Task 4**:
   ```bash
   python part-c-stats-hypothesis.py
   ```

10 **Execute Descriptive Stats & Hypothesis Testing for Task 5**:
   ```bash
   python charts.py
   ```

11. **Module D **:
   ```bash
   python part_d_model.py
   ```

12. **Execute Machine Learning Churn Predictive Models**:
   ```bash
   python contract.py
   ```

13. **Run RAG Evaluation Grid & Prompt Ablation**:
   ```bash
   python rag.py
   ```

14. **Run RAG Evaluation Grid & Prompt Ablation**:
   ```bash
   python guards.py
   ```

15. **Start the Streamlit Care Desk Interface App**:
    ```bash
    streamlit run app.py
    ```

16. **Start the Streamlit Care Desk Interface App**:
    ```bash
    pytest -q tests/test_app.py
    ```


17. **Run LLM Information Extraction**:
    ```bash
    python part_e_extract.py
    ```

18. **Construct High-Risk Operational Priority Queues**:
    ```bash
    python part_e_queue.py
    ```






B-1. Engine Selection and Set Operations Trade-offs
Engine Selection on 100 Million Rows: For a nightly job scaling up to 100 million rows, DuckDB is the clear and optimal engine choice. Although our measurements on a small mock table show SQLite, pandas, and DuckDB all executing within milliseconds, DuckDB's vectorized query execution engine and columnar layout allow it to aggregate large volumes of data with massive speed. SQLite is fundamentally a row-oriented, single-threaded OLTP database which degrades rapidly during deep analytic aggregations, and Pandas requires loading the entire dataset into memory, which would lead to an Out-Of-Memory (OOM) crash on 100 million rows.
UNION vs UNION ALL: In query q05, UNION ALL counts 1,501 rows because it keeps all records from both sets without checking for duplicates. UNION counts 1,261 rows because it applies an expensive deduplication step to discard intersecting records.
Use UNION ALL when you need an absolute sum of both events or when you know the underlying sets are mutually exclusive (which saves sorting/deduplication overhead).
Use UNION when you require unique memberships across multiple subqueries and must strictly eliminate overlapping duplicate records.


Part B-2. Constraint Error Prevention and Downstream Impacts
fk_unknown_plan:

Mistake Prevented: Prevents assigning non-existent plans (such as P99) to a subscriber record.
Downstream Consequence: Without this check, subsequent data warehouse runs would encounter missing prices and features, causing key metrics (like total monthly revenue) to be calculated incorrectly or causing unhandled exceptions during inner joins.
pk_duplicate:

Mistake Prevented: Enforces unique primary keys for every subscriber (subscriber_id), blocking duplicate registrations under the same ID.
Downstream Consequence: Without this restriction, multiple distinct customer profiles would share the same unique ID, resulting in non-deterministic record merges, inaccurate customer counts, and duplicate rows in downstream business reports.
unique_phone:

Mistake Prevented: Rejects duplicate phone numbers across different subscriber accounts.
Downstream Consequence: Without it, distinct customers could register with identical phone numbers, leading to security breaches where sensitive billing alerts, one-time passwords, or personal support details are sent to the wrong individual.
not_null_name:

Mistake Prevented: Prevents inserting subscriber records that lack an associated customer name (NULL).
Downstream Consequence: Without it, downstream automation tools would crash when trying to generate personalized invoices, or generate empty customer fields in automated outreach, emails, and retention dashboards.
fk_unknown_subscriber:

Mistake Prevented: Blocks tickets from being created for non-existent subscribers (subscriber_id).
Downstream Consequence: Without it, orphaned support tickets would be fed into the priority queue, wasting expensive agent or LLM resources attempting to resolve cases for accounts that do not exist.


Part C Answers
C-1. Hypothesis Testing Analysis
T1 (One-Sample t-test):

H0: The mean resolution time of closed tickets is equal to 24 hours.
H1: The mean resolution time is different from 24 hours.
Why this test: Compares the mean of a single continuous sample metric against a standard static value.
Decision: We reject H0; the average resolution time is statistically different (longer) than 24 hours.
T2 (Two-Sample t-test):

H0: The mean resolution time is equal for weekday and weekend tickets.
H1: The mean resolution times differ.
Why this test: Compares means of two mutually exclusive continuous groups.
Decision: We fail to reject H0; there is no statistical evidence that weekday and weekend resolution times differ.
T3 (Paired t-test):

H0: The mean difference in agent working hours before and after the intervention is zero.
H1: The mean difference is non-zero.
Why this test: Evaluates identical subjects measured across two sequential time stages.
Decision: We reject H0; the program resulted in a statistically significant reduction in resolution times.
T4 (One-way ANOVA):

H0: The mean resolution time is equal across all four metro cities.
H1: At least one city's mean resolution time differs from the others.
Why this test: Evaluates mean variance across three or more distinct categorical groups.
Decision: We reject H0; there are statistically significant differences in ticket resolution times among the metro cities.
T5 (Chi-square test of Independence):

H0: The support channel mix does not depend on the subscriber's city.
H1: Support channel mix depends on the city.
Why this test: Evaluates association between two independent categorical factors.
Decision: We reject H0; there is a statistically significant association between a subscriber's city and the support channel they use.

C-2. Error Rates and Power Trade-offs

Type I Error Rates: Measured at approximately  5.5%−6.8%  across sample sizes of 40 and 160 under a true mean of 24.
Power (1 - Type II Error): Under a true mean of 28, statistical power dramatically rises from  ≈26.0%  at  𝑛=40  to  ≈89.1%  at  𝑛=160 .
Incremental review cost: Tripling the sample size by adding 120 tickets per study yields a massive  63.1%  power boost, shifting the study from highly underpowered to scientifically reliable.

C-3. Visual Communication Strategy

City Bar Chart:
Audience: Operations Managers.
Message: Average resolution time is highest in Hyderabad at 30.1 hours and lowest in Bengaluru at 23.5 hours.
Type Choice: A bar chart effectively highlights comparative magnitude differences among distinct groups.
Resolution Histogram:
Audience: Quality Assurance Teams.
Message: Ticket resolutions peak between 15 to 20 hours with a strong right skew extending past 60 hours.
Type Choice: A histogram displays the underlying shape, center, and skewness of continuous metric distributions.
Correlation Heatmap:
Audience: Retention Researchers.
Message: High-priority tickets exhibit strong positive relationships with overall resolution times.
Type Choice: A correlation matrix compactly visualizes cross-feature dependency patterns across high-dimensional matrices.

C-4. Outlier Analysis and Operational Thresholds

Proposed Rule: Use the IQR 1.5 threshold to identify slow tickets ( >59.9  hours).
Operational Count: Flags 160 tickets for manual review.
Trade-offs: Shifting to a looser IQR 1.0 rule flag 254 tickets, overwhelming reviewers with normal tickets. Shifting to a stricter IQR 3.0 rule flags only 34 tickets, missing critical delays.



D-1. Leakage Identification and Production Safeguards
Identified Leaks: cancellation_reason (ROC-AUC: 1.00) and retention_offer_declined (ROC-AUC: 0.92) are major predictive leaks. They record events that occur after a subscriber has already initiated the churn process or entered retention discussions, rather than prior to it.

Production Safeguard: We recommend establishing an automated data-profiling audit in the CI/CD pipeline. This check calculates the single-feature ROC-AUC of all training candidates against the target. Any candidate feature achieving an ROC-AUC ≥ 0.90 must be automatically quarantined and excluded from training.


D-2. Model Family Selection and Overfitting Trade-offs
Model Choice: We choose to ship the baseline Logistic Regression (lr) model.
Rejections: We reject high-capacity models like Decision Trees (dt_entropy, dt_gini with training accuracies of 1.00 but cross-validated ROC-AUCs of only ≈0.67) and complex Random Forests (e.g., rf_100 with training accuracy 1.00 but CV ROC-AUC 0.85) due to severe overfitting.
Trade-off: Logistic Regression requires almost zero fitting time and presents no overfitting discrepancy (0.87 CV AUC vs 0.90 train accuracy). Standardized coefficients provide maximum interpretability, but we trade off the potential to capture non-linear feature interactions.


D-3. Imbalance Mitigation Trade-offs
Mitigation Strategy: We choose to ship class_weight_balanced.
Impact & Cost: Shifting from no correction (none) to class_weight_balanced drops test accuracy from 0.885 to 0.785, but more than doubles the churner Recall from 0.348 to 0.727. This choice costs us precision (0.361 vs 0.657), meaning we will experience a higher rate of false alarms on subscribers who were not going to leave.


D-4. Threshold Decisions by Money
F1 vs Net Value comparison: Selecting the F1-optimal threshold of 0.25 nets INR 26,380 on our 478 test subscribers. Choosing the Net-Value optimal threshold of 0.25 (which shares the same optimal peak on our grid) yields the exact same amount.
Doubled outreach cost: If our customer contact cost doubles from INR 500 to INR 1,000, the cost of false positives increases heavily. Under this scenario, the optimal decision threshold shifts to 0.65 (yielding a net value of INR 8,400), restricting retention outreach only to highly certain churners.

D-5. Business Actions derived from Coefficients
Promote Autopay Adoption: The coefficient for autopay is strongly negative (−0.948), suggesting we should run a campaign offering bill discounts to enable automatic renewal. Proactive Support Resolution: With a positive coefficient for support_calls_30d (0.316) and tickets_90d (0.603), any subscriber logging multiple service inquiries should trigger a high-priority customer care follow-up.
Correlation vs Causality: These linear weights prove strong associations within our observational dataset, but do not prove causal relationships; establishing true causality requires randomized controlled A/B experiments.


E-1. Trade-off
Attempt Stats & Cost: Adding a second attempt increases accepted tickets from 230 to 293 (+63) for a moderate cost increase in mean attempts (1.0000 to 1.2333). Adding a third attempt yields zero additional accepted tickets (stays at 293) while wastefully inflating mean attempts to 1.2567 and sending 2,503 more prompt characters. We should ship max_attempts=2 as it maximizes retrieval output while avoiding dead retry loops.
Rejections Insights: The 7 rejected tickets teach us that some prose responses fail to ever generate valid parseable JSON regardless of retry feedback loop attempts. Prompt cleaning successfully achieved a 7.41% character footprint reduction over the corpus, saving 2,278 characters of context length.

E-2. Trade-off
Threshold Impacts: Higher thresholds eliminate invalid classifications (wrong answers drop to 0 at 0.25 threshold), but dramatically raise over-refusals (from 11 up to 23), restricting model coverage.
Window with k=3: Yields massive wrong answers (up to 9) because slicing into arbitrary 20-word fragments shears core context across boundaries, presenting incomplete and confusing facts to the reader model.
Match Weakness: This offline hashing matches shared words rather than semantic meaning, meaning it fails to recognize synonyms, lowering search performance to a 0.70 hit rate.


E-3. Guard Rails
Keyword Guard: Blocks deliberate adversarial system prompt extraction but cannot block semantic paraphrases.
Length Guard: Shuts down buffer overflows but misses short malicious jailbreaks.
Character Repetition Guard: Blocks scrolling flooding attempts but misses natural text repetition.
Ablation metrics: System rules reduced hallucinations from 16 to 0 and completely blocked all 4 injection attempts.


E-4. Trade-off
Queue Performance: The risk-aware order boosts targeted churn density from 12.0% to 60.87% (representing a 4.39x Lift over base) and pushes 17 low-risk customer support cases to lower priority.
Ship Urgency-Only: When care desk resources are unlimited and operational policy dictates responding strictly to FIFO SLAs regardless of high-risk commercial retention value.


