import uuid
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# 1. Render the page header immediately so the screen is never blank on cold start
st.set_page_config(page_title="Employment Act 1955 AI Agent", page_icon="⚖️")
st.title("⚖️ Employment Act 1955 Assistant")
st.caption("Ask questions about Malaysia's Employment Act 1955. Powered by LangGraph Agentic RAG.")

# 2. Cache the heavy embedding model + LangGraph agent across user messages
@st.cache_resource(show_spinner="Loading Employment Act knowledge base & agent...")
def load_agent():
    from employ_law_agent.graph import build_agent, initial_state, get_citations
    return build_agent(), initial_state, get_citations

agent, initial_state, get_citations = load_agent()

# 3. Initialize chat history in session_state
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Ask me anything about Malaysia's Employment Act 1955 (e.g., annual leave, overtime pay, notice periods, or maternity leave).",
            "meta": None,
        }
    ]

# 4. Sidebar with sample prompts & clear button
with st.sidebar:
    st.subheader("Sample Questions")
    samples = [
        "How many days of paid annual leave is an employee entitled to after 3 years?",
        "What is the overtime rate for working on a rest day?",
        "How many days of paid maternity leave are provided under the Act?",
        "Can an employer deduct wages for lateness?",
    ]
    for s in samples:
        if st.button(s, use_container_width=True):
            st.session_state.pending_prompt = s

    st.divider()
    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = st.session_state.messages[:1]
        st.rerun()

# 5. Render existing chat bubbles
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            with st.expander("Agent Trace & Citations"):
                st.caption(msg["meta"])

# 6. Chat input box pinned at the bottom
prompt = st.chat_input("Ask an Employment Act 1955 question...")
if "pending_prompt" in st.session_state:
    prompt = st.session_state.pop("pending_prompt")

if prompt:
    # Show user message
    st.session_state.messages.append({"role": "user", "content": prompt, "meta": None})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Run LangGraph agent and display assistant bubble
    with st.chat_message("assistant"):
        with st.spinner("Checking Employment Act 1955..."):
            result = agent.invoke(
                initial_state(prompt),
                {"configurable": {"thread_id": f"web-{uuid.uuid4().hex[:8]}"}},
            )
            answer = result["answer"]
            citations = get_citations(answer)
            path_str = " → ".join(result["path"])
            meta = f"**Status:** `{result['status']}` | **Path:** `{path_str}` | **Citations:** `{citations or 'None'}`"

            st.markdown(answer)
            with st.expander("Agent Trace & Citations"):
                st.caption(meta)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "meta": meta}
    )