# pipeline/duckdb_runner.py
import duckdb
import os
import pandas as pd

DATA_DIR = os.path.join("data", "olist")

def run_sql_on_olist(sql_query: str):
    """
    Runs SQL on all CSVs in the Olist dataset using DuckDB and returns the result as a DataFrame.
    """
    print("\n⚙️ Running SQL Query...")

    con = duckdb.connect()
    for fname in os.listdir(DATA_DIR):
        if fname.endswith(".csv"):
            table_name = fname.replace(".csv", "")
            con.execute(f"CREATE OR REPLACE VIEW {table_name} AS SELECT * FROM read_csv_auto('{os.path.join(DATA_DIR, fname)}');")

    try:
        df = con.execute(sql_query).fetchdf()
        print("\n✅ Query executed successfully!\n")
        print(df.head())
        return df
    except Exception as e:
        raise RuntimeError(f"Error executing SQL: {e}")
    finally:
        con.close()