# chatbot.py
import chromadb
import openai
import streamlit as st
import random
import datetime
from chromadb.utils import embedding_functions
import os
from dotenv import load_dotenv
load_dotenv()

OPENAI_KEY =os.environ.get("OPENAI_KEY")
st.set_page_config(
    page_title="Wildfox Assistant",
    page_icon="💬",
    layout="centered"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
    * { font-family: 'Inter', sans-serif; }
    #MainMenu, footer, header { visibility: hidden; }
    .stApp { background-color: #f7f7f8; }
    .main .block-container { max-width: 720px; padding: 0 1rem 6rem 1rem; }

    .navbar {
        position: sticky; top: 0; z-index: 999; background: #fff;
        border-bottom: 1px solid #e5e7eb; padding: 14px 24px;
        display: flex; align-items: center; gap: 12px; margin-bottom: 24px;
    }
    .navbar-avatar {
        width: 38px; height: 38px;
        background: linear-gradient(135deg, #6366f1, #8b5cf6);
        border-radius: 50%; display: flex; align-items: center;
        justify-content: center; font-size: 18px;
    }
    .navbar-title { font-size: 1rem; font-weight: 600; color: #111827; margin: 0; }
    .navbar-sub   { font-size: 0.75rem; color: #10b981; margin: 0; }
    .dot {
        width: 7px; height: 7px; background: #10b981;
        border-radius: 50%; display: inline-block; margin-right: 4px;
    }

    .stButton > button {
        background: #fff !important; color: #374151 !important;
        border: 1px solid #e5e7eb !important; border-radius: 10px !important;
        padding: 10px 14px !important; font-size: 0.82rem !important;
        font-weight: 500 !important; width: 100% !important;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05) !important;
        text-align: left !important;
    }
    .stButton > button:hover {
        border-color: #6366f1 !important; color: #6366f1 !important;
        background: #f9fafb !important;
    }

    [data-testid="stChatMessage"] {
        background: transparent !important; border: none !important; padding: 4px 0 !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown {
        background: #6366f1 !important;
        border-radius: 18px 18px 4px 18px !important;
        padding: 12px 16px !important; max-width: 80% !important;
        margin-left: auto !important;
        box-shadow: 0 2px 8px rgba(99,102,241,0.25) !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown p {
        color: #fff !important; margin: 0 !important; font-size: 0.92rem !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown {
        background: #fff !important; border: 1px solid #e5e7eb !important;
        border-radius: 18px 18px 18px 4px !important;
        padding: 12px 16px !important; max-width: 80% !important;
        box-shadow: 0 1px 3px rgba(0,0,0,0.07) !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown p,
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown li {
        color: #111827 !important; font-size: 0.92rem !important; line-height: 1.6 !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) .stMarkdown a {
        color: #6366f1 !important;
    }

    code {
        background: #ede9fe !important; color: #6366f1 !important;
        padding: 2px 8px !important; border-radius: 6px !important;
        font-size: 0.85rem !important; font-weight: 600 !important;
    }

    [data-testid="stChatInput"] {
        background: #fff !important; border: 1px solid #e5e7eb !important;
        border-radius: 14px !important;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08) !important;
    }
    [data-testid="stChatInput"] textarea {
        color: #111827 !important; font-size: 0.92rem !important;
    }
    [data-testid="stChatInput"] textarea::placeholder { color: #9ca3af !important; }

    /* ✅ Hide spinner text */
    .stSpinner > div > div { visibility: hidden !important; }
    .stSpinner > div {
        border-top-color: #6366f1 !important;
        width: 20px !important; height: 20px !important;
    }

    .footer {
        text-align: center; color: #9ca3af;
        font-size: 0.75rem; padding: 16px 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Load Vector DB ──────────────────────────────────────
@st.cache_resource
def load_db():
    ef = embedding_functions.OpenAIEmbeddingFunction(
        api_key    = OPENAI_KEY,
        model_name = "text-embedding-3-small"
    )
    db = chromadb.PersistentClient(path="./vectordb")
    return db.get_collection("ginesys_kb", embedding_function=ef)

collection = load_db()
ai_client  = openai.OpenAI(api_key=OPENAI_KEY)

# ── Helpers ─────────────────────────────────────────────
def generate_ticket():
    date = datetime.datetime.now().strftime("%Y%m%d")
    return f"GNS-{date}-{random.randint(1000, 9999)}"

def search_db(question, top_k=6):
    results = collection.query(query_texts=[question], n_results=top_k)
    docs    = results["documents"][0]
    metas   = results["metadatas"][0]
    return [{"text": d, "title": m["title"], "url": m["url"]}
            for d, m in zip(docs, metas)]

def clean_answer(answer):
    """Remove source references from answer."""
    lines = answer.split("\n")
    clean = []
    for line in lines:
        # ✅ Skip lines that mention source/refer/page title links
        if any(phrase in line.lower() for phrase in [
            "for more details",
            "refer to the source",
            "source:",
            "url:",
            "you can find more",
            "more information",
            "for further details",
            "for additional details",
            "please refer",
            "reference:"
        ]):
            continue
        clean.append(line)
    return "\n".join(clean).strip()

def ask_chatbot(question):
    relevant = search_db(question, top_k=6)

    # ✅ Ticket message — no ticket number, just Orbot link
    ticket_msg = (
        "I wasn't able to find the answer in our knowledge base.\n\n"
        "Please raise a ticket at 👉 [orbit.wfxbi.com/client](https://orbit.wfxbi.com/client)\n\n"
        "Our support team will reach out to you shortly.\n"
        "📞 Call us at **8147144939**"
    )

    if not relevant:
        return ticket_msg

    context = "\n\n---\n\n".join([
        f"SOURCE: {r['title']}\nURL: {r['url']}\n\n{r['text']}"
        for r in relevant
    ])

    response = ai_client.chat.completions.create(
        model       = "gpt-4o",
        max_tokens  = 1500,
        temperature = 0.3,
        messages    = [
            {
                "role": "system",
                "content": f"""You are Wildfox, a helpful support assistant.
Answer ONLY using the content provided below.
Be clear, concise and step-by-step when explaining processes.
Do NOT mention source URLs or page references at the end of your answer.
Do NOT say "For more details refer to..." or anything similar.
Just answer the question directly and clearly.
If the answer is not in the content, reply exactly: NOT_FOUND

CONTENT:
{context}"""
            },
            *[m for m in st.session_state.messages if m["role"] != "assistant"
              or m["content"] != "Hi! I am Wildfox Assistant 🦊, how can I help you?"],
            {"role": "user", "content": question}
        ]
    )

    answer = response.choices[0].message.content.strip()

    if "NOT_FOUND" in answer:
        return ticket_msg

    return clean_answer(answer)

# ── Navbar ──────────────────────────────────────────────
st.markdown("""
<div class="navbar">
    <div class="navbar-avatar">🦊</div>
    <div>
        <div class="navbar-title">Wildfox Support Assistant</div>
        <div class="navbar-sub">
            <span class="dot"></span>Online • Replies instantly
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Init session + greeting ─────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

# ✅ Auto greeting on first load
GREETING = "Hi! I am Wildfox Assistant 🦊, how can I help you?"
if not st.session_state.messages:
    st.session_state.messages.append({
        "role":    "assistant",
        "content": GREETING
    })

# ── Chat history ─────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Chat input ───────────────────────────────────────────
if prompt := st.chat_input("Ask anything about Ginesys..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner(""):   # ✅ empty spinner — no text shown
            answer = ask_chatbot(prompt)
        st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})

# ── Footer ───────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Wildfox Support &nbsp;·&nbsp;
    📞 8147144939 &nbsp;·&nbsp;
    Available 24/7
</div>
""", unsafe_allow_html=True)