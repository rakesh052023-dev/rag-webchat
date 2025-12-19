# app.py
import os
import shutil
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rag_core import ask_rag, index_documents

# ------------------------
# App init
# ------------------------
app = FastAPI(title="RAG Web Chatbot")

# ------------------------
# CORS (open for local dev)
# ------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------
# Directories
# ------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
STATIC_DIR = BASE_DIR / "static"

DATA_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)

# ------------------------
# Static frontend
# ------------------------
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ------------------------
# Models
# ------------------------
class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


class ReindexResponse(BaseModel):
    files_indexed: int
    chunks_indexed: int


# ------------------------
# Routes
# ------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def serve_ui():
    """
    Serve frontend UI
    """
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=500, detail="index.html not found")
    return FileResponse(index_file)


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    """
    Ask question → RAG answer
    """
    answer = ask_rag(req.question)
    return ChatResponse(answer=answer)


@app.post("/api/reindex", response_model=ReindexResponse)
def reindex():
    """
    Manually rebuild vector index from data/
    """
    result = index_documents()
    return ReindexResponse(
        files_indexed=result.get("files_indexed", 0),
        chunks_indexed=result.get("chunks_indexed", 0),
    )


@app.post("/api/upload-pdf")
def upload_pdf(file: UploadFile = File(...)):
    """
    Upload PDF → save to data/ → reindex
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")

    save_path = DATA_DIR / file.filename

    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = index_documents()

        return {
            "message": "PDF uploaded and indexed successfully",
            "filename": file.filename,
            "files_indexed": result.get("files_indexed", 0),
            "chunks_indexed": result.get("chunks_indexed", 0),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
