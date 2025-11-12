# 🛍️ Olist Dataset Query Assistant

AUTHOR – SHOURYA GUPTA

The **Olist Dataset Query Assistant** is an AI-powered chatbot that allows users to interact with the **Olist Brazilian E-commerce Dataset** using **natural language**.

It automatically converts user queries into **SQL statements**, executes them on the dataset using **DuckDB**, and generates **human-readable business insights** with the help of **AI models (Gemini & Mistral)** — all through a modern **Streamlit chat interface**.

This project feels like having your own **data analyst assistant**, providing instant, context-aware answers about e-commerce performance, product trends, and customer behavior.

---

## 🧠 What It Does

- Converts natural questions into SQL automatically.
- Runs SQL directly on Olist CSV data (no database required).
- Uses AI to summarize results into plain English insights.
- Remembers previous chat context (follow-up questions).
- Works both via **CLI** and **Streamlit Chat UI**.

Example queries:
> “Which product category had the highest sales last quarter?”  
> “Show average review score for electronics.”  
> “Compare sales between São Paulo and Rio de Janeiro.”

---

## ⚙️ How to Run This Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/Shourya125/Olist-Dataset-Query-Assistant-.git
cd Olist-Dataset-Query-Assistant-


Create and Activate Virtual Environment

python3 -m venv venv
source venv/bin/activate   # For macOS/Linux
# or
venv\Scripts\activate      # For Windows


Install Dependencies

pip install -r requirements.txt

Add Environment Variables

Run in Terminal (CLI Mode)
python main.py

Run in Web Mode (Streamlit App)

streamlit run app.py

