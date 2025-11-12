# pipeline/intent_memory.py
"""
Handles contextual reformulation of user queries.
Example:
User: What is the average order value for electronics?
Next User: What about housewares?
→ Reformulates as: "What is the average order value for housewares?"
"""

def extract_contextual_intent(user_query: str, last_query: str | None) -> str:
    """
    Reformulates a short or continuation-style user query by using the previous one.
    """
    uq = user_query.lower().strip()
    lq = (last_query or "").lower().strip()

    # Trigger phrases that indicate continuation
    continuation_triggers = ["what about", "same for", "for", "and", "also", "how about"]

    # If it's a short follow-up (like "housewares" or "what about X")
    if any(uq.startswith(t) for t in continuation_triggers) or len(uq.split()) < 5:
        if "for" in lq:
            base = lq.split("for")[0].strip()
            new_subject = uq.replace("what about", "").replace("and", "").replace("also", "").replace("for", "").replace("how about", "").strip()
            return f"{base} for {new_subject}"
        else:
            return f"{lq} {uq}"

    return user_query
