#main.py
import sys
import os
import re

# --- Ensure 'pipeline' is importable ---
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# --- Imports ---
from pipeline.schema_cache import build_schema_cache, build_review_cache
from pipeline.gemini_query import generate_sql_with_gemini
from pipeline.duckdb_runner import run_sql_on_olist
from pipeline.sql_result_summary import summarize_sql_result


# --- Step 1: Build caches if missing ---
if not (os.path.exists("cache/schema_cache.json") and os.path.exists("cache/schema_faiss.index")):
    print("🧱 Building schema cache...")
    build_schema_cache()

if not (os.path.exists("cache/review_metadata.json") and os.path.exists("cache/review_faiss.index")):
    print("🧱 Building review cache (may take time)...")
    build_review_cache()

print("\n✅ Caches ready.\n")

# --- Step 2: User input ---
user_query = input("Enter your e-commerce question: ").strip()

# --- Step 3: Generate SQL using Gemini ---
sql = generate_sql_with_gemini(user_query, top_k=3)
sql = sql.replace("```sql", "").replace("```", "").strip()

# --- ✅ Fix MySQL-style date functions for DuckDB ---
# Handles DATE_SUB(..., INTERVAL 6 MONTH) even if multiline or lowercase
sql = re.sub(
    r"(?is)date_sub\s*\(\s*([\w.\(\)\s]+?)\s*,\s*interval\s+(\d+)\s+(month|day|year)\s*\)",
    r"(\1 - INTERVAL '\2 \3s')",
    sql.strip()
)

# --- Step 4: Show cleaned SQL ---
print("\n--- 🧠 Cleaned SQL ---\n")
print(sql)

# --- Step 5: Run SQL and summarize ---
try:
    print("\n⚙️ Running SQL Query...\n")
    df = run_sql_on_olist(sql)

    if df is not None and not df.empty:
        print("\n--- 📝 Human-readable summary ---\n")
        summary = summarize_sql_result(user_query, df=df, sql_error=None, max_rows=10)
        print(summary)
    else:
        summary = summarize_sql_result(user_query, df=None)
        print("\n--- 📝 Human-readable summary ---\n")
        print(summary)

except Exception as e:
    print(f"\n❌ Error executing SQL: {e}")
    summary = summarize_sql_result(user_query, df=None, sql_error=str(e))
    print("\n--- 📝 Human-readable summary ---\n")
    print(summary)
