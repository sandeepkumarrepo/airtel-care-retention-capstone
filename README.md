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
   Run the database generation script (`ba7bbd7c` cell logic in Colab or exported file):
   ```bash
   python -c "from ba7bbd7c import build_database; build_database()"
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
