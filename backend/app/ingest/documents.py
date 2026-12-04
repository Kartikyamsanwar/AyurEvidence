"""Document ingestion pipeline: PDF / HTML / text -> text extraction -> chunking -> metadata -> evidence -> embeddings."""

import hashlib
import io
import re
from html.parser import HTMLParser

from pypdf import PdfReader
from sqlalchemy import select

from app.db.models import EvidenceItem, Passage, Source
from app.db.postgres import session_scope
from app.ingest.chunking import chunk_text, clean_text, word_count
from app.ingest.indexer import index_pending
from app.services.terminology import terminology


class _HTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "nav", "footer"):
            self._skip += 1
        elif tag in ("p", "br", "div", "li", "h1", "h2", "h3", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "nav", "footer") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def extract_pages(filename: str, content: bytes) -> list[tuple[str, str]]:
    """Returns [(section_label, text)] — one entry per PDF page, or one for HTML/text."""
    name = filename.lower()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return [(f"p. {i + 1}", page.extract_text() or "") for i, page in enumerate(reader.pages)]
    text = content.decode("utf-8", errors="ignore")
    if name.endswith((".html", ".htm")) or re.search(r"<html|<body|<p>", text[:2000], re.I):
        p = _HTMLText()
        p.feed(text)
        text = "".join(p.parts)
    return [("full text", text)]


def ingest_document(*, filename: str, content: bytes, title: str, system: str, evidence_type: str,
                    evidence_level: str, authors: str | None = None, year: int | None = None,
                    url: str | None = None) -> dict:
    digest = hashlib.sha256(content).hexdigest()[:16]
    pages = extract_pages(filename, content)
    term = terminology()
    term.ensure_current()
    with session_scope() as s:
        if s.scalar(select(Source.id).where(Source.external_id == f"doc:{digest}")):
            return {"status": "duplicate", "external_id": f"doc:{digest}"}
        src = Source(source_type="uploaded_doc", system=system, title=title, authors=authors, year=year, url=url,
                     external_id=f"doc:{digest}", curation_status="fetched", license_note=f"uploaded file {filename}")
        s.add(src)
        s.flush()
        n_chunks, n_evidence = 0, 0
        for section, page_text in pages:
            for chunk in chunk_text(clean_text(page_text)):
                if word_count(chunk) < 25:
                    continue
                p = Passage(source_id=src.id, chunk_index=n_chunks, section=section, text=chunk, token_count=word_count(chunk))
                s.add(p)
                s.flush()
                n_chunks += 1
                mentions = term.extract(chunk)
                treat = next((m for m in mentions if m.entity_type in ("plant", "formulation", "drug")), None)
                cond = next((m for m in mentions if m.entity_type == "condition"), None)
                if not treat:
                    continue  # keep the passage searchable, but only treatment-linked chunks become evidence items
                s.add(EvidenceItem(
                    evidence_id=f"DOC-{src.id}-{n_chunks}", treatment=treat.canonical_name, treatment_entity_id=treat.entity_id,
                    system=system, intended_use=cond.canonical_name if cond else None,
                    condition_entity_id=cond.entity_id if cond else None, benefit=None,
                    evidence_type=evidence_type, evidence_level=evidence_level, source_id=src.id, passage_id=p.id,
                    citation=f"{authors + '. ' if authors else ''}{title}{f' ({year})' if year else ''}, {section}",
                    page_section=section, confidence=0.5,
                ))
                n_evidence += 1
        source_id = src.id
    indexed = index_pending(lambda *_: None, source_ids=[source_id])
    return {"status": "ingested", "source_id": source_id, "chunks": n_chunks, "evidence_items": n_evidence, "indexed": indexed}
