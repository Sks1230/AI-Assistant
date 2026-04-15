import streamlit as st
import asyncio

# Fix event loop
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

from langchain_ollama import OllamaLLM
from duckduckgo_search import DDGS

st.set_page_config(page_title="🤖 AI Agent", layout="wide")

st.title("🤖 Ultimate AI Agent (AutoGPT Style)")

# 🔍 Internet search
def search_web(query):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=3):
            results.append(r["body"])
    return "\n".join(results)

# 🧠 AI model
llm = OllamaLLM(model="llama3")

# 💬 User input
task = st.text_area("Enter your task:")

if st.button("Run Agent"):
    if not task:
        st.warning("Enter a task")
    else:
        with st.spinner("Agent thinking... 🤖"):

            # STEP 1: Plan
            plan_prompt = f"""
You are an AI agent.

Break this task into steps:

Task: {task}

Steps:
"""
            plan = llm.invoke(plan_prompt)

            st.subheader("🧠 Plan")
            st.write(plan)

            # STEP 2: Search
            search_data = search_web(task)

            st.subheader("🌐 Internet Data")
            st.write(search_data)

            # STEP 3: Final answer
            final_prompt = f"""
You are an AI agent.

Task: {task}

Plan:
{plan}

Internet Data:
{search_data}

Now give a final structured answer:
"""
            response = ""

            with st.chat_message("assistant"):
                placeholder = st.empty()

                for chunk in llm.stream(final_prompt):
                    response += chunk
                    placeholder.markdown(response + "▌")

                placeholder.markdown(response)