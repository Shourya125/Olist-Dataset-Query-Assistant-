# # pipeline/sql_result_summary.py

# import os
# import pandas as pd
# from dotenv import load_dotenv
# from google import genai
# from google.genai import types

# # 🧠 Import the new focused knowledge module
# from pipeline.focused_knowledge.ecommerce_knowledge import get_focused_context

# # --- Load environment variables ---
# load_dotenv()
# API_KEY = os.getenv("GOOGLE_API_KEY")
# if not API_KEY:
#     raise ValueError("GOOGLE_API_KEY missing in .env")

# # --- Initialize Gemini client ---
# client = genai.Client(api_key=API_KEY)


# def summarize_sql_result(user_query: str, df: pd.DataFrame = None, sql_error: str = None, max_rows: int = 10) -> str:
#     """
#     Summarizes SQL results into a natural, context-aware, and user-friendly answer.
#     Adds relevant e-commerce knowledge dynamically (product insights, freight context, etc.)
#     using the focused knowledge layer.
#     """

#     # --- SQL Error Case ---
#     if sql_error:
#         return (
#             f"⚠️ There was a problem running the SQL query.\n"
#             f"I couldn’t fetch the data for: “{user_query}”.\n"
#             f"Try rephrasing your question — for example: "
#             f"'Which product category had the most sales in the last six months?'"
#         )

#     # --- Empty Result Case ---
#     if df is None or df.empty:
#         return (
#             f"I couldn’t find any relevant data for your query — “{user_query}”. "
#             f"It seems there were no matching records for the requested period or filters."
#         )

#     # --- Prepare sample of results ---
#     sample_df = df.head(max_rows)
#     rows_text = sample_df.to_csv(index=False)

#     # --- Enrich with focused e-commerce knowledge ---
#     extra_context = get_focused_context(user_query)

#     # --- Prompt for Gemini ---
#     prompt = f"""
# You are a helpful and insightful e-commerce data analyst for the Olist dataset.

# The user asked:
# "{user_query}"

# Here is a sample of the SQL result:
# {rows_text}

# Additional domain knowledge (to enrich your understanding):
# {extra_context}

# Your task:
# Write a clear, conversational, and natural answer that:
# - Starts by restating the user’s query context naturally.
# - Focuses on insights the user can easily understand (product categories, regions, time periods, totals, or patterns).
# - Integrates domain reasoning from the extra context naturally.
# - Avoids mentioning SQL, tables, or IDs.
# - Keeps a professional, business-analyst tone.
# - Adds one short takeaway or insight if relevant.

# Examples:
# ❌ "The SQL shows product_id 53b36df67ebb7c41585e8d54d6772e08 had 207 sales."
# ✅ "In the past two quarters, electronics had the highest sales, driven by strong demand for home tech devices."

# Now write your best possible answer:
# """

#     try:
#         # --- Generate summary with Gemini ---
#         response = client.models.generate_content(
#             model="gemini-2.5-flash",
#             contents=[prompt],
#             config=types.GenerateContentConfig(temperature=0.3, max_output_tokens=512)
#         )

#         # --- Extract clean text safely ---
#         if hasattr(response, "text") and response.text:
#             return response.text.strip()

#         # Fallback: Extract from candidates if .text not available
#         if hasattr(response, "candidates") and response.candidates:
#             cand = response.candidates[0]
#             if hasattr(cand, "content") and cand.content.parts:
#                 return cand.content.parts[0].text.strip()

#         return "⚠️ I couldn’t summarize that result clearly. Try rephrasing your question."

#     except Exception as e:
#         # --- Graceful failure with error message ---
#         return (
#             f"Sorry, I had trouble summarizing that data due to a technical issue.\n"
#             f"Error details (for debugging): {e}\n"
#             f"Please try again later or rephrase your question."
#         )


# pipeline/sql_result_summary.py

import os
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from google import genai
from google.genai import types

# 🧠 Import your focused e-commerce knowledge layer
from pipeline.focused_knowledge.ecommerce_knowledge import get_focused_context

# --- Load environment variables ---
load_dotenv()
OPENROUTER_KEY = os.getenv("OPENROUTER_API_KEY")
GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")

# --- Initialize Clients ---
mistral_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_KEY
) if OPENROUTER_KEY else None

gemini_client = genai.Client(api_key=GOOGLE_KEY) if GOOGLE_KEY else None


# --------------------------------------------------------
# Local summarizer for privacy-safe data handling
# --------------------------------------------------------

def summarize_dataframe_locally(df: pd.DataFrame, max_cols: int = 10) -> str:
    """
    Convert SQL result DataFrame into a compact statistical summary.
    This ensures no raw or sensitive data is sent to the model.
    Handles thousands of rows efficiently.
    """
    summary_lines = []
    summary_lines.append(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns.")

    for col in df.columns[:max_cols]:
        dtype = str(df[col].dtype)
        col_data = df[col].dropna()
        n_unique = col_data.nunique()
        examples = col_data.astype(str).unique()[:3]
        line = f"• {col} ({dtype}) — {n_unique} unique values, samples: {', '.join(examples)}"
        summary_lines.append(line)

        if pd.api.types.is_numeric_dtype(df[col]):
            desc = col_data.describe().to_dict()
            stats = {k: round(v, 2) for k, v in desc.items() if isinstance(v, (int, float))}
            summary_lines.append(f"  Stats: {stats}")

    return "\n".join(summary_lines)


# --------------------------------------------------------
# Main summarization function
# --------------------------------------------------------

def summarize_sql_result(user_query: str, df: pd.DataFrame = None, sql_error: str = None, max_rows: int = 10) -> str:
    """
    Summarizes SQL results or gracefully explains errors to the user.
    Uses Mistral first (OpenRouter), then Gemini fallback.
    Handles both large results and SQL syntax failures gracefully.
    """

    # --- Handle SQL Error (humanized response) ---
    if sql_error:
        print(f"⚠️ SQL Error captured: {sql_error}")
        # Don't expose internal DuckDB error text
        friendly_msg = (
            "Hmm, I had trouble running that analysis. "
            "It looks like there was a problem with how the query was structured. "
            "Let me recheck the data logic and try again — "
            "could you rephrase your question slightly? For example:\n\n"
            "🟢 'Show me the top-selling product categories in the last 6 months.'\n"
            "🟢 'Which city had the highest average order value this year?'"
        )
        return friendly_msg

    # --- Handle Empty Result ---
    if df is None or df.empty:
        return (
            f"I couldn’t find any relevant data for your query — “{user_query}”. "
            f"It seems there were no matching records for the requested filters or period."
        )

    # --- Local summarization ---
    df_summary = summarize_dataframe_locally(df)
    extra_context = get_focused_context(user_query)

    # --- Unified prompt for models ---
    prompt = f"""
You are an expert e-commerce data analyst working with the Olist dataset.

User question:
"{user_query}"

Here’s a structured summary of the SQL output (aggregated, safe to read):
{df_summary}

Relevant e-commerce knowledge:
{extra_context}

Write a concise, conversational business summary that:
- Focuses on the insights (categories, performance, regions, etc.)
- Avoids mentioning SQL or tables
- Adds one brief takeaway insight
"""

    # --- Try Mistral first ---
    if mistral_client:
        try:
            print("🧠 Using Mistral-7B for summarization...")
            response = mistral_client.chat.completions.create(
                model="mistralai/mistral-7b-instruct",
                messages=[
                    {"role": "system", "content": "You are a senior e-commerce data analyst."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=500,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"⚠️ Mistral summarization failed: {e}")

    # --- Fallback to Gemini ---
    if gemini_client:
        try:
            print("💡 Falling back to Gemini-2.5-Flash...")
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash",
                contents=[prompt],
                config=types.GenerateContentConfig(temperature=0.3, max_output_tokens=512)
            )
            text = getattr(response, "text", "").strip()
            if text:
                return text
        except Exception as e:
            print(f"⚠️ Gemini summarization failed: {e}")

    # --- Local Fallback ---
    print("⚠️ Both models unavailable — returning local fallback summary.")
    return (
        f"⚠️ Unable to generate a business summary right now.\n"
        f"Here’s an overview of your data:\n\n{df_summary}"
    )

