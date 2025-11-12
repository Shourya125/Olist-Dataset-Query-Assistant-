# pipeline/intent_via_gemini.py
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise ValueError("GOOGLE_API_KEY missing in .env")

client = genai.Client(api_key=API_KEY)


def classify_intent_with_gemini(user_query: str) -> str:
    """
    Use Gemini to classify into 'schema' or 'hybrid'.
    Falls back to heuristic if API fails or returns unexpected output.
    """
    prompt = f"""
You are an assistant that must decide if a question needs review (sentiment/rating/comment) context.

Return exactly one word:
- 'schema'  → if the question is about sales, orders, revenue, counts, etc. (no review/sentiment)
- 'hybrid'  → if the question mentions reviews, ratings, feedback, sentiment, or combines reviews with sales.

Question: {user_query}
"""
    try:
        resp = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[prompt],
            config=types.GenerateContentConfig(temperature=0)
        )
        text = (resp.text or "").strip().lower()
    except Exception:
        text = ""

    if "hybrid" in text:
        return "hybrid"
    if "schema" in text:
        return "schema"

    # fallback heuristic
    q = user_query.lower()
    review_k = ["review", "rating", "feedback", "comment", "sentiment", "score"]
    return "hybrid" if any(k in q for k in review_k) else "schema"