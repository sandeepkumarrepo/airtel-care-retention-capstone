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

2. **Ingest Raw Ticket API Records**:
   ```bash
   python part_a_ingest.py
   ```

3. **Clean Subscriber Base & Run Imputation Experiments**:
   ```bash
   python part_a_clean.py
   ```

4. **Load Cleaned Datasets & Build Care Database**:
   ```bash
   python build_database.py
   ```
Or 
```bash
   python build_db.py
   ```

5. **Execute SQLite Analytical Queries**:
   ```bash
   python run_queries.py
   ```

6. **Run SQL vs Pandas/DuckDB Reconciliation**:
   ```bash
   python part_b_reconcile.py
   ```

7. **Execute Descriptive Stats & Hypothesis Testing for Task 1 to Task 4**:
   ```bash
   python -c part-c-stats-hypothesis
   ```

8. **Execute Machine Learning Churn Predictive Models**:
   ```bash
   python -c "from part_d import run_ml_pipeline; run_ml_pipeline()" # or execute the python commands in part_d cells
   ```

9. **Run RAG Evaluation Grid & Prompt Ablation**:
   ```bash
   python rag.py
   ```

10. **Run LLM Information Extraction**:
    ```bash
    python part_e_extract.py
    ```

11. **Construct High-Risk Operational Priority Queues**:
    ```bash
    python part_e_queue.py
    ```

12. **Start the Streamlit Care Desk Interface App**:
    ```bash
    streamlit run app.py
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






