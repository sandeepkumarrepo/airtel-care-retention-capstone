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

7. **Execute Descriptive Stats & Hypothesis Testing**:
   ```bash
   python -c "from ca193071 import run_part_c_stats; run_part_c_stats()"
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
