# pipeline/retriever.py
from sentence_transformers import SentenceTransformer
from typing import List, Tuple

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


def retrieve_relevant_schema(user_query: str, schema_texts: List[str], schema_index, top_k: int = 3) -> List[str]:
    q_emb = embedding_model.encode([user_query], convert_to_numpy=True)
    distances, indices = schema_index.search(q_emb, top_k)
    hits = [schema_texts[i] for i in indices[0] if 0 <= i < len(schema_texts)]
    return hits


def retrieve_relevant_reviews(user_query: str, review_meta: List[dict], review_index, top_k: int = 3) -> List[dict]:
    q_emb = embedding_model.encode([user_query], convert_to_numpy=True)
    distances, indices = review_index.search(q_emb, top_k)
    hits = [review_meta[i] for i in indices[0] if 0 <= i < len(review_meta)]
    return hits


def retrieve_hybrid(user_query: str, schema_texts, schema_index, review_meta, review_index, top_k: int = 3) -> Tuple[List[str], List[dict]]:
    schema_hits = retrieve_relevant_schema(user_query, schema_texts, schema_index, top_k)
    review_hits = retrieve_relevant_reviews(user_query, review_meta, review_index, top_k)
    return schema_hits, review_hits