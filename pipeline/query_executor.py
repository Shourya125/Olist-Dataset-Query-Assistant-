# pipeline/query_executor.py
import duckdb

def execute_sql(sql_query: str):
    """
    Executes Gemini-generated SQL queries directly on Olist CSVs using DuckDB.
    """
    db = duckdb.connect()

    csv_dir = "data/olist"

    # Register CSVs as views
    db.execute(f"CREATE OR REPLACE VIEW orders AS SELECT * FROM '{csv_dir}/olist_orders_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW reviews AS SELECT * FROM '{csv_dir}/olist_order_reviews_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW products AS SELECT * FROM '{csv_dir}/olist_products_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW customers AS SELECT * FROM '{csv_dir}/olist_customers_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW order_items AS SELECT * FROM '{csv_dir}/olist_order_items_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW payments AS SELECT * FROM '{csv_dir}/olist_order_payments_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW sellers AS SELECT * FROM '{csv_dir}/olist_sellers_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW geolocation AS SELECT * FROM '{csv_dir}/olist_geolocation_dataset.csv';")
    db.execute(f"CREATE OR REPLACE VIEW translation AS SELECT * FROM '{csv_dir}/product_category_name_translation.csv';")

    try:
        result_df = db.execute(sql_query).fetchdf()
        return result_df
    except Exception as e:
        print(f"⚠️ SQL Execution Error: {e}")
        return None
