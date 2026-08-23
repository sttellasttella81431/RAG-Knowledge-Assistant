from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Generator

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field, HttpUrl
from sqlalchemy import ForeignKey, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from rag_core import Chunk, Retriever, citation_for, extract_file_text, extract_web_text, generate_answer, split_into_chunks


BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(BASE_DIR / 'rag.db').as_posix()}")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(nullable=False)
    source_type: Mapped[str] = mapped_column(default="file")
    source_url: Mapped[str | None] = mapped_column(nullable=True)
    created_at: Mapped[str] = mapped_column(default=lambda: datetime.now().isoformat())
    chunks: Mapped[list[DocumentChunk]] = relationship(back_populates="document", cascade="all, delete-orphan")


class DocumentChunk(Base):
    __tablename__ = "chunks"
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int | None] = mapped_column(nullable=True)
    document: Mapped[Document] = relationship(back_populates="chunks")


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=10)


class UrlRequest(BaseModel):
    url: HttpUrl


class Citation(BaseModel):
    document: str
    page: int | None
    relevance: float
    preview: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieval_mode: str
    generation_mode: str


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(title="RAG Knowledge Assistant API", version="1.0.0", description="Grounded question answering over an indexed knowledge base.", lifespan=lifespan)


def get_db() -> Generator[Session, None, None]:
    database = SessionLocal()
    try:
        yield database
    finally:
        database.close()


def build_retriever(database: Session) -> Retriever:
    rows = database.scalars(select(DocumentChunk).join(DocumentChunk.document)).all()
    return Retriever(Chunk(row.document_id, row.document.name, row.content, row.page_number) for row in rows)


def save_document(database: Session, name: str, source_type: str, source_url: str | None, sections: list[tuple[str, int | None]]) -> Document:
    document = Document(name=name, source_type=source_type, source_url=source_url)
    database.add(document)
    database.flush()
    for text, page in sections:
        for content in split_into_chunks(text):
            database.add(DocumentChunk(document_id=document.id, content=content, page_number=page))
    database.commit()
    database.refresh(document)
    return document


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    return {"status": "ok", "service": "rag-knowledge-assistant"}


@app.get("/api/v1/documents", tags=["documents"])
def list_documents(database: Session = Depends(get_db)) -> list[dict]:
    documents = database.scalars(select(Document).order_by(Document.created_at.desc())).all()
    return [{"id": document.id, "name": document.name, "source_type": document.source_type, "source_url": document.source_url, "chunks": len(document.chunks), "created_at": document.created_at} for document in documents]


@app.post("/api/v1/documents/upload", status_code=status.HTTP_201_CREATED, tags=["documents"])
async def upload_document(file: UploadFile = File(...), database: Session = Depends(get_db)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".pdf", ".txt", ".md", ".html", ".htm"}:
        raise HTTPException(status_code=415, detail="Supported files: PDF, TXT, Markdown, and HTML")
    destination = UPLOAD_DIR / Path(file.filename or "upload.txt").name
    destination.write_bytes(await file.read())
    sections = extract_file_text(destination)
    document = save_document(database, destination.name, "file", None, sections)
    return {"id": document.id, "name": document.name, "chunks": len(document.chunks)}


@app.post("/api/v1/documents/url", status_code=status.HTTP_201_CREATED, tags=["documents"])
async def index_url(payload: UrlRequest, database: Session = Depends(get_db)) -> dict:
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            response = await client.get(str(payload.url))
            response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(status_code=400, detail=f"Could not fetch URL: {error}") from error
    text = extract_web_text(response.text)
    if len(text) < 30:
        raise HTTPException(status_code=422, detail="The webpage did not contain enough readable text")
    document = save_document(database, str(payload.url), "web", str(payload.url), [(text, None)])
    return {"id": document.id, "name": document.name, "chunks": len(document.chunks)}


@app.post("/api/v1/ask", response_model=AnswerResponse, tags=["question-answering"])
def ask_question(payload: QuestionRequest, database: Session = Depends(get_db)) -> AnswerResponse:
    matches = build_retriever(database).search(payload.question, payload.top_k)
    generation_mode = "openai" if os.getenv("OPENAI_API_KEY") and matches else "extractive-fallback"
    return AnswerResponse(
        answer=generate_answer(payload.question, matches),
        citations=[Citation(**citation_for(chunk, score)) for chunk, score in matches],
        retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
        generation_mode=generation_mode,
    )
