import os
import glob
from typing import List, Dict, Any

import requests
import chromadb
from chromadb.config import Settings
from pypdf import PdfReader

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "rag_collection"

# Ollama settings:
# - On Windows bare-metal: OLLAMA_BASE_URL defaults to http://localhost:11434
# - Inside Docker: we set OLLAMA_BASE_URL to http://host.docker.internal:11434
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")

OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_EMBED_URL = f"{OLLAMA_BASE_URL}/api/embeddings"


# --------------------------------------------------------------------
# ChromaDB helpers
# --------------------------------------------------------------------

def get_chroma_client() -> chromadb.ClientAPI:
    """Create (or reuse) a persistent Chroma client."""
    os.makedirs(CHROMA_DIR, exist_ok=True)
    client = chromadb.PersistentClient(
        path=CHROMA_DIR,
        settings=Settings(
            anonymized_telemetry=False,
        ),
    )
    return client


def get_chroma_collection():
    client = get_chroma_client()
    collection = client.get_or_create_collection(COLLECTION_NAME)
    return collection


# --------------------------------------------------------------------
# PDF loading & chunking
# --------------------------------------------------------------------

def read_pdf_text(path: str) -> str:
    """Extract plain text from a PDF using pypdf."""
    reader = PdfReader(path)
    parts: List[str] = []
    for page in reader.pages:
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt.strip():
            parts.append(txt)
    return "\n\n".join(parts)


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 200) -> List[str]:
    """
    Simple character-based chunking.
    chunk_size and overlap are in characters (not tokens).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = " ".join(text.split())

    if not text:
        return []

    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap  # move with overlap
    return chunks


def load_all_documents() -> List[Dict[str, Any]]:
    """
    Read all PDFs from DATA_DIR, chunk them, and return a list of
    {id, text, metadata}.
    """
    docs: List[Dict[str, Any]] = []
    pdf_paths = glob.glob(os.path.join(DATA_DIR, "*.pdf"))

    doc_id_counter = 0
    for pdf_path in pdf_paths:
        filename = os.path.basename(pdf_path)
        print(f"Reading PDF: {pdf_path}")
        try:
            full_text = read_pdf_text(pdf_path)
        except Exception as e:
            print(f"  !! Error reading {pdf_path}: {e}")
            continue

        chunks = chunk_text(full_text)
        print(f"  -> {len(chunks)} chunks")

        for i, chunk in enumerate(chunks):
            doc_id_counter += 1
            doc_id = f"doc_{doc_id_counter}"
            docs.append(
                {
                    "id": doc_id,
                    "text": chunk,
                    "metadata": {
                        "source": filename,
                        "chunk_index": i,
                    },
                }
            )

    return docs


# --------------------------------------------------------------------
# Embeddings using Ollama
# --------------------------------------------------------------------

def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Get embeddings from Ollama's /api/embeddings endpoint.
    Each text becomes one vector.
    """
    vectors: List[List[float]] = []

    for t in texts:
        t = t or ""
        payload = {
            "model": OLLAMA_MODEL,
            "prompt": t,
        }
        resp = requests.post(OLLAMA_EMBED_URL, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()

        # Expected: {"embedding": [float, ...], ...}
        emb = data.get("embedding")
        if emb is None:
            raise RuntimeError(f"Ollama embedding error: {data}")
        vectors.append(emb)

    return vectors


# --------------------------------------------------------------------
# Indexing into ChromaDB
# --------------------------------------------------------------------

def index_documents() -> Dict[str, Any]:
    """
    Read all PDFs from DATA_DIR, compute embeddings via Ollama,
    and store them into ChromaDB.
    Called when you hit the "Reindex" button.
    """
    collection = get_chroma_collection()

    print("Loading documents from data/ ...")
    docs = load_all_documents()
    if not docs:
        return {
            "status": "no_docs",
            "message": f"No PDFs found in '{DATA_DIR}'.",
        }

    texts = [d["text"] for d in docs]
    ids = [d["id"] for d in docs]
    metadatas = [d["metadata"] for d in docs]

    print(f"Embedding and storing {len(texts)} chunks...")

    # Clear any existing docs in the collection
    try:
        collection.delete(where={})
    except Exception:
        # If the collection is empty, delete may fail silently; ignore
        pass

    embeddings = embed_texts(texts)

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    return {
        "status": "ok",
        "chunks_indexed": len(texts),
        "files": list({m["source"] for m in metadatas}),
    }


# --------------------------------------------------------------------
# Query & generation using Ollama
# --------------------------------------------------------------------

def retrieve_context(question: str, k: int = 4) -> List[str]:
    """
    Query ChromaDB for top-k similar chunks to the question.
    """
    collection = get_chroma_collection()

    query_emb = embed_texts([question])[0]

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=k,
    )

    docs = results.get("documents", [[]])[0]
    return docs


def build_prompt(question: str, context_chunks: List[str]) -> str:
    """
    Build a prompt for the LLM using retrieved context + user question.
    """
    context_text = "\n\n---\n\n".join(context_chunks)

    prompt = f"""You are a helpful assistant that answers questions ONLY using the provided context.

If the answer is not present in the context, say "I’m not sure based on the provided documents."

Context:
{context_text}

User question:
{question}

Answer clearly and concisely:"""
    return prompt


def _call_ollama_generate(prompt: str) -> str:
    """
    Call Ollama's /api/generate endpoint with the given prompt
    and return the full response string (non-streaming).
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    resp = requests.post(OLLAMA_GENERATE_URL, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    # Expected: {"response": "...", "done": true, ...}
    answer = data.get("response", "")
    return answer.strip()


def ask_rag(question: str) -> str:
    """
    Main RAG pipeline:
    - Retrieve relevant chunks from ChromaDB
    - Build prompt with context
    - Call Ollama to generate an answer
    Returns: answer string (used by app.py)
    """
    try:
        context_chunks = retrieve_context(question, k=6)
    except Exception as e:
        print("Error retrieving from ChromaDB:", e)
        return (
            "I couldn’t retrieve anything from the knowledge base. "
            "Try reindexing your PDFs first."
        )

    if not context_chunks:
        return (
            "I couldn’t find any relevant information in the indexed documents. "
            "Please add PDFs to the 'data' folder and click Reindex."
        )

    prompt = build_prompt(question, context_chunks)

    try:
        answer = _call_ollama_generate(prompt)
    except Exception as e:
        print("Error calling Ollama:", e)
        return (
            "Error calling the local model (Ollama). "
            "Check that Ollama is running and the model "
            f"'{OLLAMA_MODEL}' is available."
        )

    return answer
