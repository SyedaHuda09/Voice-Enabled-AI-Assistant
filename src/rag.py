"""Document ingestion, semantic retrieval, and grounded answer generation."""
from dataclasses import dataclass
from io import BytesIO
from typing import Iterable

import faiss
import numpy as np
from openai import OpenAI
from pypdf import PdfReader

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"


@dataclass
class Chunk:
    text: str
    source: str


def extract_text(filename: str, data: bytes) -> str:
    """Extract text from a PDF or UTF-8 TXT upload."""
    suffix = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    if suffix == "pdf":
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if suffix == "txt":
        return data.decode("utf-8", errors="replace").strip()
    raise ValueError(f"Unsupported file type: .{suffix}. Upload PDF or TXT files.")


def split_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    """Split text into overlapping character chunks."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        chunks.append(cleaned[start:end])
        if end == len(cleaned):
            break
        start = max(end - overlap, start + 1)
    return chunks


def build_index(client: OpenAI, documents: Iterable[tuple[str, bytes]]):
    """Create an in-memory FAISS index from uploaded (filename, bytes) pairs."""
    chunks: list[Chunk] = []
    for filename, data in documents:
        text = extract_text(filename, data)
        chunks.extend(Chunk(part, filename) for part in split_text(text))

    if not chunks:
        raise ValueError("No readable text was found in the uploaded documents.")

    vectors: list[list[float]] = []
    batch_size = 64
    for start in range(0, len(chunks), batch_size):
        batch = [item.text for item in chunks[start:start + batch_size]]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)

    matrix = np.asarray(vectors, dtype="float32")
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index, chunks


def answer_question(client: OpenAI, index, chunks: list[Chunk], question: str, top_k: int = 4) -> tuple[str, list[str]]:
    """Retrieve relevant passages and answer only from the supplied context."""
    embedded = client.embeddings.create(model=EMBEDDING_MODEL, input=[question])
    query_vector = np.asarray([embedded.data[0].embedding], dtype="float32")
    faiss.normalize_L2(query_vector)

    count = min(top_k, len(chunks))
    scores, indices = index.search(query_vector, count)
    selected = [chunks[int(i)] for i in indices[0] if i >= 0]
    context = "\n\n".join(
        f"[Source: {item.source}]\n{item.text}" for item in selected
    )
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful document question-answering assistant. "
                    "Answer using only the supplied document excerpts. "
                    "If the excerpts do not contain the answer, clearly say you "
                    "could not find the answer in the uploaded documents. "
                    "Do not invent facts. Mention relevant source filenames."
                ),
            },
            {
                "role": "user",
                "content": f"Document excerpts:\n{context}\n\nQuestion: {question}",
            },
        ],
    )
    sources = list(dict.fromkeys(item.source for item in selected))
    return response.choices[0].message.content or "I could not generate an answer.", sources
