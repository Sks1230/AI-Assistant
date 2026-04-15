import streamlit as st
import asyncio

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

# 🌐 Internet search function
def search_web(query):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=3):
            results.append(r["body"])
    return "\n".join(results)

# UI config
st.set_page_config(page_title="🔥 AI Assistant", layout="wide")

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    if st.button("🧹 Clear Chat"):
        st.session_state.chat_history = []

    st.markdown("---")
    st.caption("PDF + Internet AI 🚀")

# Title
st.title("🤖 AI Assistant")
st.caption("Chat with PDF + Internet (No API)")

# Session state
if "db" not in st.session_state:
    st.session_state.db = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# 📄 Process PDF
if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    with st.spinner("📄 Processing PDF..."):
        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        docs = splitter.split_documents(documents)

        texts = []
        for doc in docs:
            content = doc.page_content
            if content and isinstance(content, str):
                content = content.strip()
                if len(content) > 20:
                    texts.append(content)

        if not texts:
            st.error("❌ No valid text found in PDF")
            st.stop()

        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        st.session_state.db = FAISS.from_texts(texts[:500], embeddings)

    st.success("✅ PDF ready!")

# 💬 Show chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 💬 Input
user_input = st.chat_input("Ask something...")

if user_input:
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    try:
        llm = OllamaLLM(model="llama3")

        context = ""
        if st.session_state.db:
            docs = st.session_state.db.similarity_search(user_input, k=2)
            context = "\n".join([d.page_content[:500] for d in docs])

        # 🔥 HYBRID LOGIC (PDF → Internet)
        if not context or len(context.strip()) < 50:
            web_data = search_web(user_input)

            prompt = f"""
You are a helpful AI assistant.

Use the internet data below to answer clearly.

Internet Data:
{web_data}

Question:
{user_input}
"""
            response = llm.invoke(prompt)

        else:
            prompt = f"""
Answer using the PDF context below.

Context:
{context}

Question:
{user_input}
"""
            response = llm.invoke(prompt)

        # Show response
        with st.chat_message("assistant"):
            st.markdown(response)

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": response
        })

    except Exception as e:
        st.error(f"Error: {e}")