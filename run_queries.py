"""Run every named query in queries.sql against data/care.db and write outputs/sql_<name>.csv.
Provided verbatim. Usage:  python run_queries.py"""
import os
import re
import sqlite3

import pandas as pd

os.makedirs("outputs", exist_ok=True)
con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")
text = open("queries.sql", encoding="utf-8").read()
parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
for name, sql in zip(parts[1::2], parts[2::2]):
    df = pd.read_sql_query(sql.strip().rstrip(";"), con)
    df.to_csv("outputs/sql_%s.csv" % name, index=False)
    print(name, df.shape)

con.close()

# Copy q09_features output to outputs/subscriber_features.csv
import shutil
shutil.copy("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")
print("Features successfully copied to outputs/subscriber_features.csv")