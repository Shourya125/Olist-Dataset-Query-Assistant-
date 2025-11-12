import os, json
from ddgs import DDGS
from dotenv import load_dotenv
from google import genai

load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")

client = genai.Client(api_key=API_KEY)
BASE_PATH = os.path.dirname(__file__)
CONTEXT_PATH = os.path.join(BASE_PATH, "ecommerce_context.json")
CACHE_PATH = os.path.join("cache", "knowledge_cache.json")

# Load static base knowledge
with open(CONTEXT_PATH, "r") as f:
    ECOM_CONTEXT = json.load(f)

def fetch_web_context(query: str) -> str:
    """Fetch short domain-specific snippets from DuckDuckGo."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query + " e-commerce Brazil", max_results=2))
        snippets = [r["body"] for r in results if "body" in r]
        return " ".join(snippets[:2])
    except Exception as e:
        return f"⚠️ Web lookup failed: {e}"

def fetch_with_gemini(query: str) -> str:
    """Ask Gemini for context when web info is missing."""
    try:
        prompt = f"Briefly explain this in the context of Brazilian e-commerce: {query}"
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=[prompt])
        return getattr(resp, "text", "").strip()
    except Exception:
        return ""

def cache_context(query: str, info: str):
    """Store newly learned context locally."""
    if not info: return
    os.makedirs("cache", exist_ok=True)
    data = {}
    if os.path.exists(CACHE_PATH):
        data = json.load(open(CACHE_PATH))
    data[query] = info
    json.dump(data, open(CACHE_PATH, "w"), indent=2)

def get_cached_context(query: str):
    if os.path.exists(CACHE_PATH):
        data = json.load(open(CACHE_PATH))
        for k, v in data.items():
            if k.lower() in query.lower():
                return v
    return ""

def get_focused_context(query: str) -> str:
    """Combine static, cached, and dynamic domain knowledge."""
    context = []
    q_lower = query.lower()

    # --- Static category context ---
    for cat, desc in ECOM_CONTEXT["product_categories"].items():
        if cat in q_lower:
            context.append(f"📦 About {cat}: {desc}")

    # --- General context ---
    if "freight" in q_lower or "shipping" in q_lower:
        context.extend(ECOM_CONTEXT["freight_insights"])
    if "delivery" in q_lower:
        context.extend(ECOM_CONTEXT["delivery_patterns"])
    if "trend" in q_lower or "growth" in q_lower or "market" in q_lower:
        context.extend(ECOM_CONTEXT["market_trends"])

    # --- Cached knowledge ---
    cached = get_cached_context(query)
    if cached:
        context.append(cached)

    # --- Dynamic enrichment if needed ---
    if len(" ".join(context)) < 100:
        external_info = fetch_web_context(query) or fetch_with_gemini(query)
        if external_info:
            context.append(external_info)
            cache_context(query, external_info)

    return "\n".join(context)
