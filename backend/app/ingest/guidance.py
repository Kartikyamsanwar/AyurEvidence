"""Stores MedlinePlus health-topic guidance as `clinical_guidance` evidence (seed time or live, on demand)."""

from sqlalchemy import select

from app.db import neo4j_store
from app.db.models import Entity, EntitySynonym, EvidenceItem, Passage, Source
from app.db.postgres import session_scope
from app.ingest.chunking import truncate_words, word_count
from app.services import medlineplus


def _slug(s: str) -> str:
    from app.ingest.seed import slug

    return slug(s)


def guidance_evidence_id(condition_name: str) -> str:
    return f"MLP-{_slug(condition_name)}"


def ingest_topic(topic: dict, condition_id: int, condition_name: str) -> str | None:
    """Returns the evidence id (existing or new)."""
    ev_id = guidance_evidence_id(condition_name)
    with session_scope() as s:
        if s.get(EvidenceItem, ev_id):
            return ev_id
        ext = f"medlineplus:{topic['url']}"
        src = s.scalar(select(Source).where(Source.external_id == ext))
        if not src:
            src = Source(source_type="medlineplus", system="modern", external_id=ext, url=topic["url"],
                         title=f"MedlinePlus — {topic['title']}", authors="National Library of Medicine",
                         license_note="MedlinePlus health-topic summary (U.S. NLM, public domain)")
            s.add(src)
            s.flush()
        text = truncate_words(f"{topic['title']}. {topic['summary']}", 360)
        passage = Passage(source_id=src.id, section="Health topic summary", text=text, token_count=word_count(text))
        s.add(passage)
        s.flush()
        advice = medlineplus.advice_sentences(topic["summary"])
        s.add(EvidenceItem(
            evidence_id=ev_id, treatment="General care (MedlinePlus)", system="modern",
            intended_use=condition_name, condition_entity_id=condition_id,
            benefit=" ".join(advice) or truncate_words(topic["summary"], 60),
            evidence_type="clinical_guidance", evidence_level="patient_guideline", source_id=src.id, passage_id=passage.id,
            citation=f"MedlinePlus [Internet]. Bethesda (MD): National Library of Medicine (US). {topic['title']}. {topic['url']}",
            page_section="Health topic summary", confidence=0.8,
        ))
    return ev_id


def ensure_condition_entity(topic: dict) -> tuple[int, str]:
    """Find or create a condition entity for a MedlinePlus topic (grows coverage for unseen symptoms)."""
    name = topic["title"]
    with session_scope() as s:
        e = s.scalar(select(Entity).where(Entity.entity_type == "condition", Entity.canonical_name.ilike(name)))
        if not e:
            e = Entity(entity_type="condition", canonical_name=name, attributes={"source": "medlineplus_live"})
            s.add(e)
            s.flush()
            for alt in {a for a in topic.get("alt_titles", []) if a and a.lower() != name.lower()}:
                s.add(EntitySynonym(entity_id=e.id, synonym=alt[:200]))
            try:
                neo4j_store.upsert_entities([{"eid": e.id, "entity_type": "condition", "name": name, "latin_name": None,
                                              "sanskrit_name": None, "system": None}])
            except Exception:
                pass
        return e.id, e.canonical_name


def fetch_for_condition(condition_id: int, condition_name: str, search_term: str | None = None) -> str | None:
    topic = medlineplus.best_topic(search_term or condition_name)
    if not topic:
        return None
    return ingest_topic(topic, condition_id, condition_name)
