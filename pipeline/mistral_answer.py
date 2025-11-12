# # pipeline/mistral_answer.py
# import os
# import requests
# from dotenv import load_dotenv

# load_dotenv()
# OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# if not OPENROUTER_API_KEY:
#     raise ValueError("Missing OPENROUTER_API_KEY in .env file")

# def generate_answer_with_mistral(user_query: str, sql_query: str, sql_output: str) -> str:
#     """
#     Uses Mistral via OpenRouter to convert SQL result into a human-like answer.
#     """
#     prompt = f"""
# You are a data analysis assistant.

# The user asked: "{user_query}"

# Here is the SQL query that was run:
# {sql_query}

# Here is the result of that query:
# {sql_output}

# Explain the result to the user in a natural and clear way.
# If the result contains rows, summarize key insights.
# If it's a number or aggregate, interpret what it means.
# Do NOT show SQL or technical details.
# """

#     url = "https://openrouter.ai/api/v1/chat/completions"
#     headers = {
#         "Authorization": f"Bearer {OPENROUTER_API_KEY}",
#         "Content-Type": "application/json",
#     }

#     data = {
#         "model": "mistralai/mistral-7b-instruct",
#         "messages": [{"role": "user", "content": prompt}],
#         "temperature": 0.4,
#     }

#     response = requests.post(url, headers=headers, json=data)
#     if response.status_code != 200:
#         raise RuntimeError(f"Mistral API error: {response.text}")

#     return response.json()["choices"][0]["message"]["content"].strip()
