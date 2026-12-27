import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, load_stores

st.title("Airtel Care Desk")


@st.cache_resource
def get_store():
    """Build the chunk store once, using the configuration chosen in E2."""
    with open("outputs/rag_choice.json", encoding="utf-8") as f:
        choice = json.load(f)
    _, stores = load_stores()
    return stores[choice["strategy"]], choice


store, choice = get_store()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        st.warning("Blocked: " + decision)
        outcome = "blocked: " + decision
    else:
        reply = answer(store, question, choice["k"], choice["threshold"])
        if reply in (FALLBACK, REFUSAL):
            st.error(reply)
            outcome = "no answer"
        else:
            st.success(reply)
            outcome = "answered"
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("**History**")
for item in reversed(st.session_state.history):
    st.sidebar.markdown("%s  \n*%s*" % (item["question"], item["outcome"]))
    st.sidebar.divider()