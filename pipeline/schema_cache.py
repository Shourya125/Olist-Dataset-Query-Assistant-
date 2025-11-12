# pipeline/schema_cache.py
import os
import json
import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Optional Gemini support
try:
    from google import genai
    from google.genai.types import Content
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

DATA_DIR = os.path.join("data", "olist")
CACHE_DIR = "cache"

SCHEMA_CACHE = os.path.join(CACHE_DIR, "schema_cache.json")
SCHEMA_INDEX = os.path.join(CACHE_DIR, "schema_faiss.index")

REVIEW_META = os.path.join(CACHE_DIR, "review_metadata.json")
REVIEW_INDEX = os.path.join(CACHE_DIR, "review_faiss.index")

EMBEDDING_DIM = 384  # For SentenceTransformer fallback
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
GEMINI_EMBED_MODEL = "models/text-embedding-004"

# Shared embedding model (fallback)
model = SentenceTransformer(EMBED_MODEL_NAME)

# Gemini client (if available)
if GEMINI_AVAILABLE and "GOOGLE_API_KEY" in os.environ:
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
else:
    client = None


def infer_schema_from_csvs(data_dir: str):
    """
    Read CSV headers and produce a schema dict and descriptions.
    Uses Gemini if available, otherwise falls back to heuristics.
    """
    schema = {}
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Data directory '{data_dir}' not found.")
    for fname in os.listdir(data_dir):
        if not fname.endswith(".csv"):
            continue
        table = fname.replace(".csv", "")
        path = os.path.join(data_dir, fname)
        try:
            df = pd.read_csv(path, nrows=20)
        except Exception:
            continue

        # --- Try Gemini-based schema inference ---
        if client:
            try:
                prompt = f"""
                Analyze the dataset and explain each column in one sentence.
                CSV columns: {', '.join(df.columns)}.
                Return valid JSON: {{ "column_name": {{"datatype": "type", "description": "description"}} }}
                """
                response = client.models.generate_content(
                    model="gemini-1.5-pro",
                    contents=Content(parts=[prompt])
                )
                schema_json = json.loads(response.text)
                schema[table] = schema_json
                print(f"[Gemini] Schema inferred for '{table}'.")
                continue
            except Exception as e:
                print(f"[Gemini] Failed for '{table}': {e}. Falling back to heuristic.")

        # --- Fallback heuristic-based inference ---
        cols = {}
        for c in df.columns:
            dtype = str(df[c].dtype)
            lc = c.lower()
            if "id" in lc:
                desc = f"Identifier column '{c}'"
            elif "date" in lc or "time" in lc or "timestamp" in lc:
                desc = f"Date/time column '{c}'"
            elif "price" in lc or "value" in lc or "amount" in lc:
                desc = f"Monetary/numeric column '{c}'"
            elif "review" in lc or "comment" in lc:
                desc = f"Review/comment text column '{c}'"
            else:
                desc = f"Column '{c}' of type {dtype}"
            cols[c] = {"datatype": dtype, "description": desc}
        schema[table] = cols
    return schema


def build_schema_texts(schema_dict: dict):
    texts = []
    for table, cols in schema_dict.items():
        col_texts = [f"{col} ({meta['datatype']}): {meta['description']}" for col, meta in cols.items()]
        texts.append(f"Table: {table}. Columns: " + "; ".join(col_texts))
    return texts


def build_schema_cache():
    """
    Build schema texts, embed them using Gemini (if available), and write FAISS index + JSON.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(SCHEMA_CACHE) and os.path.exists(SCHEMA_INDEX):
        print("Schema cache exists — skipping build.")
        return

    print("Building schema cache...")
    schema = infer_schema_from_csvs(DATA_DIR)
    texts = build_schema_texts(schema)

    # --- Use Gemini embeddings if available ---
    if client:
        print("Using Gemini embeddings...")
        embeddings = []
        for t in texts:
            try:
                emb = client.models.embed_content(
                    model=GEMINI_EMBED_MODEL,
                    content=t
                )
                embeddings.append(emb.embedding.values)
            except Exception as e:
                print(f"[Gemini] Embedding failed for text: {e}")
        embeddings = np.array(embeddings, dtype="float32")
        embed_dim = embeddings.shape[1] if len(embeddings) > 0 else EMBEDDING_DIM
    else:
        print("Using SentenceTransformer embeddings...")
        embeddings = model.encode(texts, convert_to_numpy=True)
        embed_dim = EMBEDDING_DIM

    # --- Save FAISS index ---
    index = faiss.IndexFlatL2(embed_dim)
    index.add(embeddings)
    faiss.write_index(index, SCHEMA_INDEX)

    with open(SCHEMA_CACHE, "w") as f:
        json.dump({"schema": schema, "texts": texts}, f, indent=2)

    print(f"Saved schema cache ({len(texts)} entries).")


def build_review_cache():
    """
    Build review metadata and review embeddings with metadata.
    Additionally map order_id -> product_id if order_items CSV available.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    if os.path.exists(REVIEW_META) and os.path.exists(REVIEW_INDEX):
        print("Review cache exists — skipping build.")
        return

    review_csv = os.path.join(DATA_DIR, "olist_order_reviews_dataset.csv")
    if not os.path.exists(review_csv):
        print(f"No review CSV at {review_csv}; skipping review cache build.")
        return

    print("Building review cache (this may take a while)...")
    df = pd.read_csv(review_csv)
    df = df.dropna(subset=["review_comment_message"])

    order_items_csv = os.path.join(DATA_DIR, "olist_order_items_dataset.csv")
    order_to_products = {}
    if os.path.exists(order_items_csv):
        try:
            oi = pd.read_csv(order_items_csv, usecols=["order_id", "product_id"])
            grouped = oi.groupby("order_id")["product_id"].agg(list).to_dict()
            order_to_products = {str(k): v for k, v in grouped.items()}
            print("Loaded order_items mapping to link reviews -> product_id.")
        except Exception:
            order_to_products = {}

    review_meta = []
    review_texts = []
    for _, row in df.iterrows():
        order_id = str(row.get("order_id", "")) if not pd.isna(row.get("order_id")) else ""
        product_ids = order_to_products.get(order_id, []) if order_to_products else []
        meta = {
            "review_id": str(row.get("review_id", "")),
            "order_id": order_id,
            "product_ids": product_ids,
            "review_score": float(row.get("review_score")) if not pd.isna(row.get("review_score")) else None,
            "review_comment": str(row.get("review_comment_message", ""))[:1000]
        }
        review_meta.append(meta)
        review_texts.append(f"Score: {meta['review_score']} — {meta['review_comment']}")

    if not review_texts:
        print("No review texts found after filtering; skipping.")
        return

    print("Encoding review embeddings...")
    embeddings = model.encode(review_texts, convert_to_numpy=True)
    index = faiss.IndexFlatL2(EMBEDDING_DIM)
    index.add(embeddings)
    faiss.write_index(index, REVIEW_INDEX)

    with open(REVIEW_META, "w") as f:
        json.dump(review_meta, f, indent=2)

    print(f"Saved review cache ({len(review_meta)} reviews).")


def build_and_save_all():
    build_schema_cache()
    build_review_cache()


def load_schema_cache():
    if not (os.path.exists(SCHEMA_CACHE) and os.path.exists(SCHEMA_INDEX)):
        raise FileNotFoundError("Schema cache missing; run build_schema_cache() or build_and_save_all().")
    with open(SCHEMA_CACHE, "r") as f:
        data = json.load(f)
    index = faiss.read_index(SCHEMA_INDEX)
    return data["schema"], data["texts"], index


def load_review_cache():
    if not (os.path.exists(REVIEW_META) and os.path.exists(REVIEW_INDEX)):
        raise FileNotFoundError("Review cache missing; run build_review_cache() or build_and_save_all().")
    with open(REVIEW_META, "r") as f:
        meta = json.load(f)
    index = faiss.read_index(REVIEW_INDEX)
    return meta, index
