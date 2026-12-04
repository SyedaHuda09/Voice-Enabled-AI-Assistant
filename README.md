# Voice-Enabled AI Assistant

A voice-first document assistant that lets you ask spoken questions about your own PDF and text files. It transcribes audio, retrieves relevant document passages with embeddings and FAISS, generates an answer grounded in the retrieved context, and reads the answer aloud.

## Features
- Record a question in the Streamlit interface
- Speech-to-text transcription with OpenAI audio transcription
- Retrieval-augmented generation (RAG) over uploaded PDF and TXT documents
- Semantic search using OpenAI embeddings and FAISS
- Context-grounded answers with source filenames
- Text-to-speech responses
- Typed-question fallback when a microphone is unavailable

## Architecture
1. **Input:** microphone recording or typed question.
2. **Transcription:** audio is transcribed into text.
3. **Ingestion:** uploaded documents are extracted, chunked, embedded, and indexed.
4. **Retrieval:** FAISS returns relevant chunks for the question.
5. **Answer generation:** the model answers using retrieved context and is instructed to say when the documents do not contain the answer.
6. **Speech output:** the answer can be converted into audio.

## Project structure
```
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

## Setup

### 1. Create and activate a virtual environment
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
Copy `.env.example` to `.env` and add your OpenAI API key:
```env
OPENAI_API_KEY=your_api_key_here
```
Never commit your real API key. The app also accepts Streamlit secrets or an environment variable.

### 4. Run
```bash
streamlit run app.py
```
Upload PDF or TXT files, record or type a question, and ask the assistant.

## Models
The default transcription, embedding, chat, and text-to-speech models are set in `src/audio.py` and `src/rag.py`. Change them to models enabled for your API account if needed.

## Limitations
- An OpenAI API key and internet access are required.
- Transcription, embeddings, chat, and speech generation incur API usage costs.
- The initial version indexes documents for the current app session; it does not persist a vector database between restarts.
- Scanned PDFs may need OCR before their text can be retrieved.
- Answers depend on the quality and content of uploaded documents.

## Responsible use
Do not upload confidential or sensitive documents unless you are comfortable processing them through the configured API provider. Verify answers against the source documents before relying on them.

## License
No license is currently specified. Add one if you want to define reuse permissions.
