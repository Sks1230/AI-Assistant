import streamlit as st
import asyncio

# Fix event loop
try:
    asyncio.get_running_loop()
except RuntimeError:
    asyncio.set_event_loop(asyncio.new_event_loop())

from langchain_ollama import OllamaLLM
from duckduckgo_search import DDGS

st.set_page_config(page_title="👑 GOD LEVEL AI", layout="wide")

st.title("👑 Multi-Agent AI System")

llm = OllamaLLM(model="llama3")

# 🌐 search
def search_web(query):
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=5):
            results.append(r["body"])
    return "\n".join(results)

task = st.text_area("Enter your task")

if st.button("Run AI Team 🚀"):
    if not task:
        st.warning("Enter task")
    else:
        with st.spinner("AI Team working... 🤖👥"):

            # 🧠 Planner
            planner_prompt = f"""
You are a PLANNER AI.

Break the task into clear steps.

Task: {task}
"""
            plan = llm.invoke(planner_prompt)
            st.subheader("🧠 Planner Output")
            st.write(plan)

            # 🔍 Researcher
            research_data = search_web(task)
            st.subheader("🔍 Research Data")
            st.write(research_data)

            # ✍️ Writer
            writer_prompt = f"""
You are a WRITER AI.

Task: {task}

Plan:
{plan}

Research:
{research_data}

Write a detailed answer:
"""
            draft = llm.invoke(writer_prompt)
            st.subheader("✍️ Draft")
            st.write(draft)

            # 🧪 Reviewer
            reviewer_prompt = f"""
You are a REVIEWER AI.

Improve this answer:
{draft}

Make it clearer, structured, and better.
"""
            final = ""

            with st.chat_message("assistant"):
                placeholder = st.empty()

                for chunk in llm.stream(reviewer_prompt):
                    final += chunk
                    placeholder.markdown(final + "▌")

                placeholder.markdown(final)