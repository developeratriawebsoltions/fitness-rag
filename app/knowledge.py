"""Load and chunk the curated fitness knowledge base."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

FRONT_MATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


class KnowledgeBaseError(RuntimeError):
    """Raised when the knowledge base is missing or malformed."""


@dataclass(frozen=True)
class LoadedKnowledgeBase:
    documents: list[Document]
    file_hashes: dict[str, str]


def _parse_markdown(path: Path, kb_dir: Path) -> tuple[Document, str]:
    raw = path.read_text(encoding="utf-8")
    if not raw.strip():
        raise KnowledgeBaseError(f"Knowledge-base file is empty: {path.name}")

    front_matter: dict[str, Any] = {}
    body = raw
    match = FRONT_MATTER_RE.match(raw)
    if match:
        try:
            parsed = yaml.safe_load(match.group(1)) or {}
        except yaml.YAMLError as exc:
            raise KnowledgeBaseError(
                f"Invalid YAML front matter in {path.name}: {exc}"
            ) from exc
        if not isinstance(parsed, dict):
            raise KnowledgeBaseError(f"Front matter in {path.name} must be a mapping.")
        front_matter = parsed
        body = raw[match.end() :].strip()

    if not body:
        raise KnowledgeBaseError(f"Knowledge-base file has no body: {path.name}")

    h1_match = H1_RE.search(body)
    title = str(front_matter.get("title") or "").strip()
    if not title and h1_match:
        title = h1_match.group(1).strip()
    if not title:
        title = path.stem.replace("-", " ").replace("_", " ").title()

    category = str(front_matter.get("category") or "general").strip()
    source = path.relative_to(kb_dir).as_posix()
    document = Document(
        page_content=body,
        metadata={
            "source": source,
            "title": title,
            "category": category,
        },
    )
    return document, hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_knowledge_base(kb_dir: Path) -> LoadedKnowledgeBase:
    """Read every Markdown file under ``kb_dir`` with its content hash."""

    kb_dir = Path(kb_dir)
    if not kb_dir.is_dir():
        raise KnowledgeBaseError(f"Knowledge-base directory not found: {kb_dir}")

    paths = sorted(kb_dir.rglob("*.md"))
    if not paths:
        raise KnowledgeBaseError(f"No Markdown files found in: {kb_dir}")

    documents: list[Document] = []
    file_hashes: dict[str, str] = {}
    for path in paths:
        document, digest = _parse_markdown(path, kb_dir)
        documents.append(document)
        file_hashes[document.metadata["source"]] = digest
    return LoadedKnowledgeBase(documents=documents, file_hashes=file_hashes)


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """Split documents by H2/H3 headings, then into bounded-size chunks."""

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("##", "section"), ("###", "subsection")],
        strip_headers=False,
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks: list[Document] = []
    for document in documents:
        sections = header_splitter.split_text(document.page_content)
        for section in sections:
            merged = {**document.metadata, **section.metadata}
            section_parts = [
                str(merged.get("section") or "").strip(),
                str(merged.get("subsection") or "").strip(),
            ]
            section_label = " > ".join(part for part in section_parts if part) or "Overview"
            section_document = Document(
                page_content=section.page_content,
                metadata={**merged, "section": section_label},
            )
            for piece in text_splitter.split_documents([section_document]):
                content = piece.page_content.strip()
                if not content:
                    continue
                piece_metadata = {
                    "source": str(piece.metadata["source"]),
                    "title": str(piece.metadata["title"]),
                    "category": str(piece.metadata["category"]),
                    "section": section_label,
                }
                chunk_index = len(chunks)
                identity = (
                    f"{chunk_index}|{piece_metadata['source']}|{section_label}|{content}"
                )
                piece_metadata["chunk_id"] = hashlib.sha256(
                    identity.encode("utf-8")
                ).hexdigest()[:32]
                chunks.append(
                    Document(page_content=content, metadata=piece_metadata)
                )

    if not chunks:
        raise KnowledgeBaseError("Knowledge base produced no chunks.")
    return chunks
