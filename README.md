# Voice-Enabled AI Assistant

I built this voice-first document assistant so users can ask spoken or typed questions about their own PDF and text files. The application transcribes audio, retrieves relevant document passages, generates an answer grounded in the retrieved context, and can read the answer aloud.

## Features I implemented

- A Streamlit interface for recording a spoken question.
- Speech-to-text transcription using an OpenAI audio transcription endpoint.
- RAG over uploaded PDF and TXT documents.
- Semantic search using OpenAI embeddings and FAISS.
- Context-grounded answers with source filenames.
- Text-to-speech responses.
- A typed-question fallback when a microphone is unavailable.

## How it works

1. **Input:** The user records a question or types it.
2. **Transcription:** Audio input is converted into text.
3. **Document ingestion:** Uploaded files are extracted, chunked, embedded, and indexed.
4. **Retrieval:** FAISS retrieves relevant chunks for the question.
5. **Answer generation:** The model uses retrieved context and is instructed to say when the documents do not contain the answer.
6. **Speech output:** The generated answer can be converted into audio.

## Project structure

```text
Voice-Enabled-AI-Assistant/
├── app.py
├── src/
│   ├── __init__.py
│   ├── audio.py
│   └── rag.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Run locally

### 1. Create a virtual environment

```bash
python -m venv .venv

# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the API key

Copy `.env.example` to `.env` and add an API key supported by the configured OpenAI services:

```env
OPENAI_API_KEY=your_api_key_here
```

The application also supports Streamlit secrets or an environment variable. Never commit a real API key.

### 4. Start the application

```bash
streamlit run app.py
```

Upload PDF or TXT files, record or type a question, and ask the assistant.

## Models and configuration

The default transcription, embedding, chat, and text-to-speech models are configured in `src/audio.py` and `src/rag.py`. Change them to models enabled for your API account if required.

## Limitations

- An API key and internet access are required.
- Transcription, embeddings, chat, and speech generation may incur API usage costs.
- The initial version indexes documents for the current app session; it does not persist a vector database between restarts.
- Scanned PDFs may require OCR before their text can be retrieved.
- Answer quality depends on the uploaded documents and retrieved passages.

## Responsible use

Do not upload confidential or sensitive documents unless you are comfortable processing them through the configured API provider. Verify generated answers against the source documents before relying on them.
