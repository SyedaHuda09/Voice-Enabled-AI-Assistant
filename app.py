"""Streamlit UI for the Voice-Enabled AI Assistant."""
import hashlib
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from src.audio import synthesize_speech, transcribe_audio
from src.rag import answer_question, build_index

load_dotenv()

st.set_page_config(page_title="Voice-Enabled AI Assistant", page_icon="🎙️", layout="wide")
st.title("🎙️ Voice-Enabled AI Assistant")
st.caption("Ask questions about your documents using your voice or keyboard.")

with st.sidebar:
    st.header("1. Add your documents")
    uploads = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Text-based PDFs and UTF-8 TXT files are supported.",
    )
    st.divider()
    st.header("2. API configuration")
    api_key = st.text_input(
        "OpenAI API key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Your key is used only for API calls made by this app session.",
    )

if not api_key:
    st.info("Add your OpenAI API key in the sidebar or configure OPENAI_API_KEY in your .env file.")
    st.stop()

client = OpenAI(api_key=api_key)

if "rag_index" not in st.session_state:
    st.session_state.rag_index = None
    st.session_state.rag_chunks = []
    st.session_state.index_signature = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if uploads:
    signature = tuple((item.name, hashlib.sha256(item.getvalue()).hexdigest()) for item in uploads)
    if signature != st.session_state.index_signature:
        with st.spinner("Reading documents and building the search index..."):
            try:
                documents = [(item.name, item.getvalue()) for item in uploads]
                index, chunks = build_index(client, documents)
                st.session_state.rag_index = index
                st.session_state.rag_chunks = chunks
                st.session_state.index_signature = signature
                st.success(f"Indexed {len(chunks)} text chunks from {len(uploads)} file(s).")
            except Exception as exc:
                st.session_state.rag_index = None
                st.session_state.rag_chunks = []
                st.error(f"Could not index the uploaded documents: {exc}")

if st.session_state.rag_index is None:
    st.warning("Upload at least one readable PDF or TXT document to begin.")
    st.stop()

st.header("Ask your documents")
left, right = st.columns([3, 2])
with left:
    typed_question = st.text_input("Type a question", placeholder="What are the main points in these documents?")
    if st.button("Ask typed question", type="primary", disabled=not typed_question.strip()):
        st.session_state.pending_question = typed_question.strip()

with right:
    st.markdown("**Or record a voice question**")
    recording = st.audio_input("Record your question")

if recording is not None and st.button("Transcribe and ask"):
    with st.spinner("Transcribing your recording..."):
        try:
            question = transcribe_audio(client, recording.getvalue(), ".wav")
            st.write(f"**Transcription:** {question}")
            st.session_state.pending_question = question
        except Exception as exc:
            st.error(f"Audio transcription failed: {exc}")

if st.session_state.get("pending_question"):
    question = st.session_state.pop("pending_question")
    with st.spinner("Searching your documents and generating an answer..."):
        try:
            answer, sources = answer_question(
                client,
                st.session_state.rag_index,
                st.session_state.rag_chunks,
                question,
            )
            st.session_state.messages.append({"question": question, "answer": answer, "sources": sources})
            st.session_state.latest_answer = answer
        except Exception as exc:
            st.error(f"Could not answer the question: {exc}")

for number, item in enumerate(reversed(st.session_state.messages), start=1):
    with st.container(border=True):
        st.markdown(f"**You asked:** {item['question']}")
        st.markdown(f"**Assistant:** {item['answer']}")
        if item["sources"]:
            st.caption("Sources: " + ", ".join(item["sources"]))

if st.session_state.messages:
    if st.button("🔊 Read latest answer aloud"):
        with st.spinner("Generating speech..."):
            try:
                audio_bytes = synthesize_speech(client, st.session_state.messages[-1]["answer"])
                st.audio(audio_bytes, format="audio/mpeg")
            except Exception as exc:
                st.error(f"Speech generation failed: {exc}")

if st.button("Clear conversation"):
    st.session_state.messages = []
    st.session_state.latest_answer = ""
    st.rerun()

st.caption("Note: API usage may incur charges. Check answers against your source documents.")
