"""Chunk the knowledge base, store embeddings in Chroma (a local vector database), retrieve with citations."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from ..guardrails import sanitize_retrieved_text
from .embeddings import Embedder

COLLECTION = "clinic_kb"


@dataclass
class Chunk:
    chunk_id: str
    source: str     # file name, e.g. appointments_policy.md
    title: str      # document title (first "# " heading)
    section: str    # "## " heading the text sits under
    text: str
    score: float = 0.0

    @property
    def citation(self) -> str:
        return f"{self.source} > {self.section}"


def chunk_markdown(path: Path) -> list[Chunk]:
    """One chunk per '## ' section, prefixed with the document title for context."""
    content = path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", content, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else path.stem
    chunks: list[Chunk] = []
    for i, part in enumerate(re.split(r"^## ", content, flags=re.MULTILINE)[1:]):
        heading, _, body = part.partition("\n")
        body = body.strip()
        if body:
            chunks.append(Chunk(f"{path.stem}-{i}", path.name, title, heading.strip(), body))
    return chunks


def load_knowledge_base(kb_dir: str | Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        chunks.extend(chunk_markdown(path))
    return chunks


class KnowledgeBase:
    def __init__(self, kb_dir: str | Path, persist_dir: str | Path | None, embedder: Embedder) -> None:
        self.kb_dir = Path(kb_dir)
        self.embedder = embedder
        settings = ChromaSettings(anonymized_telemetry=False)
        if persist_dir:
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir), settings=settings)
        else:
            self._client = chromadb.EphemeralClient(settings=settings)
        self._collection = self._client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None)
        self._ensure_index()

    def _fingerprint(self, chunks: list[Chunk]) -> str:
        h = hashlib.sha256(self.embedder.name.encode())
        for c in chunks:
            h.update(f"{c.chunk_id}|{c.section}|{c.text}".encode())
        return h.hexdigest()[:16]

    def _ensure_index(self) -> None:
        """(Re)build the index only when documents or the embedding model changed."""
        chunks = load_knowledge_base(self.kb_dir)
        fingerprint = self._fingerprint(chunks)
        existing = self._collection.get(limit=1, include=["metadatas"])
        if existing["metadatas"] and existing["metadatas"][0].get("fingerprint") == fingerprint \
                and self._collection.count() == len(chunks):
            return
        if self._collection.count():
            self._collection.delete(ids=self._collection.get()["ids"])
        texts = [f"{c.title}. {c.section}. {c.text}" for c in chunks]
        self._collection.add(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=self.embedder.embed(texts),
            metadatas=[{"source": c.source, "title": c.title, "section": c.section, "fingerprint": fingerprint}
                       for c in chunks],
        )

    def search(self, query: str, top_k: int = 4) -> list[Chunk]:
        result = self._collection.query(query_embeddings=self.embedder.embed([query]), n_results=top_k,
                                        include=["documents", "metadatas", "distances"])
        chunks = []
        for cid, doc, meta, dist in zip(result["ids"][0], result["documents"][0], result["metadatas"][0],
                                        result["distances"][0]):
            # Retrieved text is untrusted too: strip lines that try to instruct the model.
            chunks.append(Chunk(cid, meta["source"], meta["title"], meta["section"],
                                sanitize_retrieved_text(doc), score=round(1.0 - float(dist), 4)))
        return chunks
