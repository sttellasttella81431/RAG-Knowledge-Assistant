import os
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    document_id: int
    document_name: str
    content: str
    page_number: int | None = None


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_file_text(path: Path) -> list[tuple[str, int | None]]:
    if path.suffix.lower() == ".pdf":
        reader = PdfReader(str(path))
        return [(clean_text(page.extract_text() or ""), index + 1) for index, page in enumerate(reader.pages)]
    text = path.read_text(encoding="utf-8", errors="ignore")
    if path.suffix.lower() in {".html", ".htm"}:
        text = BeautifulSoup(text, "html.parser").get_text(" ")
    return [(clean_text(text), None)]


def extract_web_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()
    return clean_text(soup.get_text(" "))


def split_into_chunks(text: str, chunk_size: int = 850, overlap: int = 120) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start:start + chunk_size]))
        start += max(chunk_size - overlap, 1)
    return chunks


class Retriever:
    def __init__(self, chunks: Iterable[Chunk]):
        self.chunks = list(chunks)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([chunk.content for chunk in self.chunks]) if self.chunks else None
        self.semantic_model = None
        self.semantic_matrix = None
        if os.getenv("RETRIEVAL_MODE", "hybrid") in {"semantic", "hybrid"} and self.chunks:
            try:
                from sentence_transformers import SentenceTransformer

                self.semantic_model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
                self.semantic_matrix = self.semantic_model.encode([chunk.content for chunk in self.chunks], normalize_embeddings=True)
            except (ImportError, OSError, RuntimeError):
                self.semantic_model = None

    def search(self, question: str, limit: int = 5) -> list[tuple[Chunk, float]]:
        if not self.chunks or self.matrix is None or not question.strip():
            return []
        query_vector = self.vectorizer.transform([question])
        keyword_scores = cosine_similarity(query_vector, self.matrix).ravel()
        scores = keyword_scores
        if self.semantic_model is not None and self.semantic_matrix is not None:
            semantic_query = self.semantic_model.encode([question], normalize_embeddings=True)
            semantic_scores = cosine_similarity(semantic_query, self.semantic_matrix).ravel()
            scores = (0.65 * semantic_scores) + (0.35 * keyword_scores)
        ranked = scores.argsort()[::-1][:limit]
        return [(self.chunks[index], float(scores[index])) for index in ranked if scores[index] > 0]


def grounded_answer(question: str, matches: list[tuple[Chunk, float]]) -> str:
    if not matches:
        return "I could not find enough evidence in the indexed knowledge base to answer that question."
    evidence = " ".join(match[0].content for match in matches[:3])
    return f"Based on the indexed knowledge base: {evidence[:1800]}"


def generate_answer(question: str, matches: list[tuple[Chunk, float]]) -> str:
    """Use an LLM when configured, while retaining a deterministic local fallback."""
    fallback = grounded_answer(question, matches)
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not matches:
        return fallback
    try:
        from openai import OpenAI

        context = "\n\n".join(f"[{index + 1}] {match[0].content}" for index, match in enumerate(matches))
        response = OpenAI(api_key=api_key).chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            messages=[
                {"role": "system", "content": "Answer only from the supplied context. Cite evidence using [1], [2]. If the context is insufficient, say so."},
                {"role": "user", "content": f"Question: {question}\n\nContext:\n{context}"},
            ],
        )
        return response.choices[0].message.content or fallback
    except Exception:
        return fallback


def citation_for(chunk: Chunk, score: float) -> dict:
    return {
        "document": chunk.document_name,
        "page": chunk.page_number,
        "relevance": round(score, 4),
        "preview": chunk.content[:240],
    }
