#app.py
import streamlit as st
from pipeline.schema_cache import build_schema_cache, build_review_cache
from pipeline.gemini_query import generate_sql_with_gemini
from pipeline.duckdb_runner import run_sql_on_olist
from pipeline.sql_result_summary import summarize_sql_result

# --- Page Setup ---
st.set_page_config(page_title="Olist Chatbot", page_icon="🛍️", layout="wide")

# --- Custom CSS ---
st.markdown("""
<style>
body {
    background: url("https://images.unsplash.com/photo-1556742400-b5b7c5121f5e?auto=format&fit=crop&w=1950&q=80") no-repeat center center fixed;
    background-size: cover;
    color: #fff;
}
.main > div {
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
}
.header {
    text-align: center;
    font-size: 30px;
    font-weight: bold;
    padding: 14px;
    background: linear-gradient(90deg, #2ecc71, #16a085);
    color: white;
    flex: 0 0 auto;
    border-bottom: 2px solid rgba(255,255,255,0.2);
    letter-spacing: 1px;
    text-shadow: 0 2px 4px rgba(0,0,0,0.4);
}
.chat-container {
    flex: 1 1 auto;
    overflow-y: auto;
    padding: 16px;
    display: flex;
    flex-direction: column;
}
.user-msg {
    background: rgba(72,187,120,0.9);
    color: #000;
    padding: 10px 14px;
    border-radius: 16px;
    margin: 8px 0;
    text-align: right;
    max-width: 65%;
    margin-left: auto;
    box-shadow: 0 3px 6px rgba(0,0,0,0.4);
}
.bot-msg {
    background: rgba(240,240,240,0.9);
    color: #000;
    padding: 10px 14px;
    border-radius: 16px;
    margin: 8px 0;
    text-align: left;
    max-width: 65%;
    margin-right: auto;
    box-shadow: 0 3px 6px rgba(0,0,0,0.3);
}
.chat-container::-webkit-scrollbar {
    width: 8px;
}
.chat-container::-webkit-scrollbar-thumb {
    background-color: rgba(255,255,255,0.4);
    border-radius: 4px;
}
.input-bar {
    flex: 0 0 auto;
    padding: 10px 12px;
    display: flex;
    border-top: 1px solid rgba(255,255,255,0.2);
    background: rgba(20,20,20,0.85);
    backdrop-filter: blur(8px);
    align-items: center;
}
.stTextInput > div > div > input {
    background: rgba(255,255,255,0.15);
    color: white;
    border: 1px solid rgba(255,255,255,0.3);
    border-radius: 20px;
    padding: 10px 15px;
}
.stTextInput > div > div > input:focus {
    border-color: #2ecc71;
    outline: none;
}
.send-button {
    background-color: #2ecc71;
    color: white;
    border: none;
    border-radius: 50%;
    width: 40px;
    height: 40px;
    cursor: pointer;
    margin-left: 8px;
    font-size: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    transition: all 0.2s ease-in-out;
}
.send-button:hover {
    background-color: #27ae60;
}
.send-button:disabled {
    background-color: #888;
    cursor: not-allowed;
}
</style>
""", unsafe_allow_html=True)

# --- Cache setup ---
if not st.session_state.get("cache_built", False):
    with st.spinner("🔄 Building schema and review caches..."):
        build_schema_cache()
        build_review_cache()
    st.session_state["cache_built"] = True

# --- Session state setup ---
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []
if "is_processing" not in st.session_state:
    st.session_state["is_processing"] = False

# --- Header ---
st.markdown('<div class="header">🛍️ Olist Data Query Assistant</div>', unsafe_allow_html=True)

# --- Chat Display ---
chat_container = st.container()
with chat_container:
    st.markdown('<div class="chat-container" id="chat">', unsafe_allow_html=True)
    for msg in st.session_state["chat_history"]:
        st.markdown(f'<div class="user-msg">{msg["user"]}</div>', unsafe_allow_html=True)
        if msg.get("bot"):
            st.markdown(f'<div class="bot-msg">{msg["bot"]}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# --- Input Area ---
with st.form(key="chat_form", clear_on_submit=True):
    st.markdown('<div class="input-bar">', unsafe_allow_html=True)
    cols = st.columns([0.9, 0.1])
    user_input = cols[0].text_input("Type your message...", key="input_box", label_visibility="collapsed")
    send_button = cols[1].form_submit_button("➤", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

    if send_button and not st.session_state["is_processing"] and user_input.strip():
        st.session_state["is_processing"] = True
        st.session_state["chat_history"].append({"user": user_input, "bot": "⏳ Thinking..."})
        st.rerun()

# --- Process new user query ---
if st.session_state["is_processing"]:
    with st.spinner("🤖 Generating SQL and fetching results..."):
        user_input = st.session_state["chat_history"][-1]["user"]

        # 🧠 Build conversation context (last 5 turns)
        conversation_context = ""
        for msg in st.session_state["chat_history"][-5:]:
            conversation_context += f"User: {msg['user']}\n"
            if msg.get("bot"):
                conversation_context += f"Bot: {msg['bot']}\n"

        conversation_context += f"User: {user_input}\n"

        try:
            sql = generate_sql_with_gemini(conversation_context, top_k=3)
            sql_clean = sql.replace("```sql", "").replace("```", "").strip()
            df = run_sql_on_olist(sql_clean)

            if df is not None and not df.empty:
                summary = summarize_sql_result(user_input, df, max_rows=10)
            else:
                summary = "⚠️ No matching data found."
        except Exception as e:
            summary = f"❌ Error while running query: {e}"

    st.session_state["chat_history"][-1]["bot"] = summary
    st.session_state["is_processing"] = False
    st.rerun()
