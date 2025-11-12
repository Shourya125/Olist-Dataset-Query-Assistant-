# pipeline/gemini_query.py
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# --- Load environment variables ---
load_dotenv()

API_KEY = os.environ.get("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("GOOGLE_API_KEY missing in .env file")

# --- Initialize Gemini client ---
client = genai.Client(api_key=API_KEY)


def generate_sql_with_gemini(conversation_context: str, top_k: int = 3) -> str:
    """
    Generate an SQL query using Gemini 2.5 Flash given recent conversation context.
    Automatically retries on overload (503) and falls back to gemini-2.0-flash.
    """

    SYSTEM_PROMPT = """
You are an expert data analyst and SQL generator for the Olist Brazilian e-commerce dataset.

Users may ask about product categories, average order values, review scores, etc.
They may also ask follow-up questions like:
- "now for electronics"
- "same for housewares"
- "what about last year"
Use conversation context to infer what "it" or "same" refers to.

Your task:
1. Generate a single valid SQL query (DuckDB-compatible).
2. Use only these tables:
   - olist_orders_dataset
   - olist_order_items_dataset
   - olist_products_dataset
   - olist_order_payments_dataset
   - olist_order_reviews_dataset
   - olist_customers_dataset
3. Join tables properly via order_id, customer_id, product_id.
4. If the user asks for “average order value,” compute:
     AVG(payment_value) grouped by category if applicable.
5. Return only SQL fenced with ```sql``` — no explanation, no markdown.
6. Keep it short and efficient (add LIMIT when relevant).
"""

    prompt = f"{SYSTEM_PROMPT}\n\nConversation so far:\n{conversation_context.strip()}"

    # --- Retry logic for transient 503 errors ---
    models_to_try = ["gemini-2.5-flash", "gemini-2.0-flash"]  # fallback order
    for model_name in models_to_try:
        for attempt in range(3):
            try:
                print(f"🧠 Generating SQL using {model_name} (attempt {attempt + 1})...")
                response = client.models.generate_content(
                    model=model_name,
                    contents=[prompt],
                    config=types.GenerateContentConfig(temperature=0.2)
                )
                return response.text.strip()

            except Exception as e:
                error_str = str(e)
                if "503" in error_str or "UNAVAILABLE" in error_str:
                    wait_time = 2 ** attempt
                    print(f"⚠️ Gemini {model_name} overloaded. Retrying in {wait_time} seconds...")
                    import time; time.sleep(wait_time)
                else:
                    raise

        print(f"⚠️ {model_name} still unavailable after retries. Trying fallback model...")

    # --- If all retries fail ---
    raise RuntimeError("❌ Gemini API unavailable after multiple retries. Please try again later.")

