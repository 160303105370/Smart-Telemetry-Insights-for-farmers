import os
import json
from pathlib import Path
import streamlit as st
import pandas as pd

from kb_store import KBStore
from rag_pipeline import rag_answer

st.set_page_config(page_title="LLM-Powered Telemetry Insights", layout="wide")

st.title("LLM-Powered Telemetry Insights for Growers")
st.caption("Retrieve anomaly context with FAISS and get grower-friendly diagnostics via Groq LLM")

# Lazy-load KB
@st.cache_resource(show_spinner=True)
def get_kb():
    return KBStore()

kb = get_kb()

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Ask about equipment behavior")
    question = st.text_area(
        "Describe the issue in plain English",
        value="My tractor overheated and RPM dipped while torque stayed high. What likely caused it and what should I do?",
        height=120,
    )
    top_k = st.slider("Results to retrieve", 1, 10, 5)
    temperature = st.slider("LLM temperature", 0.0, 1.0, 0.2, 0.1)

    if st.button("Get diagnostics", type="primary"):
        with st.spinner("Thinking..."):
            logs_path = "./artifacts/rag_logs/app_qa.jsonl"
            answer, hits = rag_answer(
                question=question,
                kb_store=kb,
                top_k=top_k,
                temperature=temperature,
                logs_path=logs_path
            )
        st.markdown("### Suggested Diagnostic & Actions")
        st.write(answer)

        st.markdown("### Retrieved Context")
        for _, r in hits.iterrows():
            with st.expander(f"Event {int(r['doc_id'])}  ·  score={r['score']:.3f}  ·  conf={r['confidence']:.2f}"):
                st.code(r["text"])

with col_right:
    st.subheader("Knowledge Base Summary")
    kb_size = len(kb.kb_df)
    st.metric("KB documents", kb_size)
    st.write("Recent items:")
    st.dataframe(kb.kb_df[["doc_id","pred","true","confidence"]].sort_values("doc_id", ascending=False).head(10), use_container_width=True)

    st.divider()
    st.subheader("Settings")
    st.write("• Uses FAISS (cosine/IP) over SentenceTransformer embeddings")
    st.write("• Groq model from `.env`:")
    st.code(f"GROQ_MODEL={os.getenv('GROQ_MODEL','<unset>')}", language="bash")

st.sidebar.title("About")
st.sidebar.write(
    "This app grounds answers in retrieved anomaly notes (FAISS) "
    "and generates grower-friendly diagnostics with a Groq LLM."
)
