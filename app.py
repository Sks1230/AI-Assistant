import streamlit as st
import asyncio
from concurrent.futures import ThreadPoolExecutor

# Fix event loop
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from duckduckgo_search import DDGS

# ⚡ Thread pool for parallel execution
executor = ThreadPoolExecutor()

# 🌐 Fast search
def search_web(query):
    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=2):
                results.append(r["body"])
        return "\n".join(results)
    except:
        return ""

# 📄 PDF search
def search_pdf(db, query):
    try:
        docs = db.similarity_search(query, k=1)
        return "\n".join([d.page_content[:300] for d in docs])
    except:
        return ""

# ⚡ Cache DB
@st.cache_resource
def create_db(texts):
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )
    return FAISS.from_texts(texts, embeddings)

# UI
st.set_page_config(page_title="⚡ PRO AI", layout="wide")

with st.sidebar:
    st.title("⚙️ PRO Settings")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if st.button("🧹 Clear Chat"):
        st.session_state.chat_history = []

st.title("⚡ Ultra Fast PRO AI")
st.caption("Parallel AI • Instant Response 🚀")

# Session
if "db" not in st.session_state:
    st.session_state.db = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 📄 Process PDF
if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("Processing PDF..."):
        loader = PyPDFLoader("temp.pdf")
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        docs = splitter.split_documents(docs)

        texts = []
        for d in docs:
            if d.page_content and isinstance(d.page_content, str):
                t = d.page_content.strip()
                if len(t) > 20:
                    texts.append(t)

        st.session_state.db = create_db(texts[:500])

    st.success("PDF Ready ⚡")

# 💬 Chat display
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 💬 Input
user_input = st.chat_input("Ask anything...")

if user_input:
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        llm = OllamaLLM(model="phi3")

        # ⚡ PARALLEL EXECUTION
        future_pdf = executor.submit(search_pdf, st.session_state.db, user_input) if st.session_state.db else None
        future_web = executor.submit(search_web, user_input)

        pdf_context = future_pdf.result() if future_pdf else ""
        web_context = future_web.result()

        # 🧠 SMART DECISION
        if pdf_context and len(pdf_context) > 50:
            prompt = f"""
Answer using PDF:

{pdf_context}

Question: {user_input}
"""
        else:
            prompt = f"""
Answer using internet data:

{web_context}

Question: {user_input}
"""

        response = ""

        with st.chat_message("assistant"):
            placeholder = st.empty()

            for chunk in llm.stream(prompt):
                response += chunk
                placeholder.markdown(response + "▌")

            placeholder.markdown(response)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response
        })

    except Exception as e:
        st.error(str(e))