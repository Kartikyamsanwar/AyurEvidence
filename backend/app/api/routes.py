import threading

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.agents.pipeline import run_query
from app.analysis import prakriti
from app.db import neo4j_store, qdrant_store
from app.db.models import (
    AgentRun,
    Claim,
    ClaimCrosscheck,
    DatasetImport,
    Entity,
    EvalQuestion,
    EvalResult,
    EvalRun,
    EvidenceItem,
    Passage,
    SafetySignal,
    Source,
)
from app.db.postgres import get_db
from app.services import llm

router = APIRouter(prefix="/api")


# ---------------- health & stats ----------------
@router.get("/health")
def health(db: Session = Depends(get_db)):
    out = {"llm": {"provider": llm.provider(), "model": llm.model_name()}}
    try:
        out["postgres"] = {"ok": True, "evidence_items": db.scalar(select(func.count()).select_from(EvidenceItem))}
    except Exception as e:
        out["postgres"] = {"ok": False, "error": str(e)[:200]}
    try:
        out["qdrant"] = {"ok": True, "points": qdrant_store.count()}
    except Exception as e:
        out["qdrant"] = {"ok": False, "error": str(e)[:200]}
    try:
        out["neo4j"] = {"ok": True, **neo4j_store.stats()}
    except Exception as e:
        out["neo4j"] = {"ok": False, "error": str(e)[:200]}
    return out


@router.get("/stats")
def stats(db: Session = Depends(get_db)):
    def count(model, *where):
        return db.scalar(select(func.count()).select_from(model).where(*where))

    by_type = dict(db.execute(select(EvidenceItem.evidence_type, func.count()).group_by(EvidenceItem.evidence_type)).all())
    by_system = dict(db.execute(select(EvidenceItem.system, func.count()).group_by(EvidenceItem.system)).all())
    by_source = dict(db.execute(select(Source.source_type, func.count()).group_by(Source.source_type)).all())
    by_entity = dict(db.execute(select(Entity.entity_type, func.count()).group_by(Entity.entity_type)).all())
    return {
        "evidence_items": count(EvidenceItem), "sources": count(Source), "passages": count(Passage),
        "entities": count(Entity), "safety_signals": count(SafetySignal), "runs": count(AgentRun),
        "eval_questions": count(EvalQuestion), "evidence_by_type": by_type, "evidence_by_system": by_system,
        "sources_by_type": by_source, "entities_by_type": by_entity,
        "unverified_seed_sources": count(Source, Source.curation_status == "seed_unverified"),
        "claim_crosscheck": dict(db.execute(
            select(ClaimCrosscheck.status, func.count()).group_by(ClaimCrosscheck.status)).all()),
        "eval_questions_by_dataset": dict(db.execute(
            select(EvalQuestion.dataset, func.count()).group_by(EvalQuestion.dataset)).all()),
        "evidence_by_level": dict(db.execute(
            select(EvidenceItem.evidence_level, func.count()).group_by(EvidenceItem.evidence_level)).all()),
        "dataset_imports": [
            {"key": d.key, "name": d.name, "version": d.version, "url": d.url, "licence": d.licence,
             "citation": d.citation, "counts": d.counts, "notes": d.notes,
             "updated_at": d.updated_at.isoformat() if d.updated_at else None}
            for d in db.scalars(select(DatasetImport).order_by(DatasetImport.key))
        ],
    }


# ---------------- query pipeline ----------------
class QueryIn(BaseModel):
    query: str = Field(min_length=3, max_length=1000)
    condition: str = Field(default="D", pattern="^[ABCDabcd]$")


@router.post("/query")
def query(body: QueryIn):
    return run_query(body.query.strip(), body.condition.upper())


@router.get("/runs")
def runs(limit: int = 30, db: Session = Depends(get_db)):
    rows = db.scalars(select(AgentRun).where(AgentRun.eval_run_id.is_(None)).order_by(AgentRun.created_at.desc()).limit(limit)).all()
    return [{"id": r.id, "query": r.query_text, "condition": r.condition, "intent": r.intent, "status": r.status,
             "latency_ms": r.latency_ms, "created_at": r.created_at, "metrics": (r.report or {}).get("metrics", {})} for r in rows]


@router.get("/runs/{run_id}")
def run_detail(run_id: str, db: Session = Depends(get_db)):
    r = db.get(AgentRun, run_id)
    if not r:
        raise HTTPException(404)
    return {"run_id": r.id, "query": r.query_text, "condition": r.condition, "intent": r.intent, "report": r.report,
            "trace": [{"agent": s.agent, "summary": s.summary, "output": s.output, "latency_ms": s.latency_ms, "tokens": s.tokens} for s in r.steps],
            "latency_ms": r.latency_ms, "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
            "llm_provider": r.llm_provider, "llm_model": r.llm_model, "error": r.error, "mentions": (r.entities or {}).get("mentions", [])}


# ---------------- evidence / sources / entities ----------------
def _ev_dict(e: EvidenceItem, with_text=False) -> dict:
    d = {c: getattr(e, c) for c in ("evidence_id", "treatment", "system", "intended_use", "benefit", "adverse_effect",
                                    "contraindication", "interaction", "evidence_type", "evidence_level", "citation",
                                    "page_section", "confidence")}
    d["source"] = {"id": e.source.id, "type": e.source.source_type, "title": e.source.title, "url": e.source.url,
                   "year": e.source.year, "pmid": e.source.pmid, "curation_status": e.source.curation_status}
    if with_text:
        d["text"] = e.passage.text if e.passage else None
    return d


@router.get("/evidence")
def evidence(q: str | None = None, system: str | None = None, evidence_type: str | None = None, treatment: str | None = None,
             semantic: bool = False, limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    if q and semantic:
        hits = qdrant_store.search(q, system=system, evidence_types=[evidence_type] if evidence_type else None, limit=limit)
        ids = [i for h in hits for i in (h.get("evidence_ids") or [])]
        rows = {e.evidence_id: e for e in db.scalars(select(EvidenceItem).where(EvidenceItem.evidence_id.in_(ids)))}
        score = {i: h["score"] for h in hits for i in (h.get("evidence_ids") or [])}
        items = [{**_ev_dict(rows[i], True), "score": round(score[i], 3)} for i in dict.fromkeys(ids) if i in rows]
        return {"total": len(items), "items": items}
    stmt = select(EvidenceItem)
    if system:
        stmt = stmt.where(EvidenceItem.system == system)
    if evidence_type:
        stmt = stmt.where(EvidenceItem.evidence_type == evidence_type)
    if treatment:
        stmt = stmt.where(EvidenceItem.treatment.ilike(f"%{treatment}%"))
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(EvidenceItem.treatment.ilike(like), EvidenceItem.citation.ilike(like), EvidenceItem.intended_use.ilike(like),
                              EvidenceItem.benefit.ilike(like), EvidenceItem.adverse_effect.ilike(like)))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.order_by(EvidenceItem.system, EvidenceItem.treatment, EvidenceItem.evidence_id).offset(offset).limit(limit)).all()
    return {"total": total, "items": [_ev_dict(e) for e in rows]}


@router.get("/evidence/{evidence_id}")
def evidence_detail(evidence_id: str, db: Session = Depends(get_db)):
    e = db.get(EvidenceItem, evidence_id)
    if not e:
        raise HTTPException(404)
    d = _ev_dict(e, True)
    d["crosschecks"] = [_xc_dict(x) for x in db.scalars(select(ClaimCrosscheck).where(ClaimCrosscheck.evidence_id == evidence_id))]
    return d


def _xc_dict(x: ClaimCrosscheck) -> dict:
    return {"reference": x.reference, "status": x.status, "direct_terms": x.direct_terms, "related_terms": x.related_terms,
            "details": x.details, "checked_at": x.checked_at.isoformat() if x.checked_at else None}


@router.get("/claims/crosscheck")
def claim_crosscheck(db: Session = Depends(get_db)):
    """Seed traditional claims vs IMPPAT 2.0 (python -m scripts.check_traditional_claims). Review aid only."""
    rows = db.execute(select(ClaimCrosscheck, EvidenceItem).join(EvidenceItem).order_by(ClaimCrosscheck.evidence_id)).all()
    return [{"evidence_id": e.evidence_id, "treatment": e.treatment, "condition": e.intended_use, **_xc_dict(x)} for x, e in rows]


@router.get("/entities")
def entities(entity_type: list[str] | None = Query(None), system: str | None = None, q: str | None = None,
             limit: int = Query(500, ge=1, le=5000), db: Session = Depends(get_db)):
    # entity_type may repeat (?entity_type=plant&entity_type=drug); bulk imports add thousands of phytochemicals and
    # adverse effects, so callers ask for the types they need instead of the first 500 rows
    stmt = select(Entity).options(selectinload(Entity.synonyms))
    if entity_type:
        stmt = stmt.where(Entity.entity_type.in_(entity_type))
    if system:
        stmt = stmt.where(Entity.system == system)
    if q:
        stmt = stmt.where(or_(Entity.canonical_name.ilike(f"%{q}%"), Entity.latin_name.ilike(f"%{q}%")))
    return [{"id": e.id, "type": e.entity_type, "name": e.canonical_name, "latin_name": e.latin_name,
             "sanskrit_name": e.sanskrit_name, "system": e.system, "synonyms": [s.synonym for s in e.synonyms]}
            for e in db.scalars(stmt.order_by(Entity.entity_type, Entity.canonical_name).limit(limit))]


# ---------------- knowledge graph ----------------
@router.get("/graph")
def graph(entity_id: list[int] | None = Query(None), depth: int = 1):
    if not entity_id:
        rows = neo4j_store.run("MATCH (n) WHERE n:Plant OR n:Formulation RETURN n.eid AS eid LIMIT 6")
        entity_id = [r["eid"] for r in rows]
    return neo4j_store.neighbourhood(entity_id, depth=depth)


@router.get("/graph/stats")
def graph_stats():
    return neo4j_store.stats()


# ---------------- Prakriti analytics ----------------
@router.get("/prakriti/datasets")
def prakriti_datasets():
    return prakriti.datasets()


@router.get("/prakriti/analysis")
def prakriti_analysis(dataset: str = "demo_synthetic"):
    try:
        return prakriti.analyse(dataset)
    except ValueError as e:
        raise HTTPException(404, str(e))


# ---------------- evaluation ----------------
@router.get("/eval/questions")
def eval_questions(dataset: str = "project", limit: int = Query(500, ge=1, le=5000), db: Session = Depends(get_db)):
    stmt = select(EvalQuestion).where(EvalQuestion.dataset == dataset).order_by(EvalQuestion.id).limit(limit)
    return [{"id": q.id, "question": q.question, "query_type": q.query_type, "gold_evidence_ids": q.gold_evidence_ids,
             "gold_facts": q.gold_facts, "gold_adverse_effects": q.gold_adverse_effects, "annotation_status": q.annotation_status,
             "annotator": q.annotator, "dataset": q.dataset, "source_url": (q.source_ref or {}).get("url")}
            for q in db.scalars(stmt)]


class QuestionUpdate(BaseModel):
    gold_evidence_ids: list[str] | None = None
    gold_facts: list[str] | None = None
    gold_adverse_effects: list[str] | None = None
    annotation_status: str | None = None
    annotator: str | None = None


@router.put("/eval/questions/{qid}")
def update_question(qid: int, body: QuestionUpdate, db: Session = Depends(get_db)):
    q = db.get(EvalQuestion, qid)
    if not q:
        raise HTTPException(404)
    for k, v in body.model_dump(exclude_none=True).items():
        setattr(q, k, v)
    db.commit()
    return {"ok": True}


class EvalIn(BaseModel):
    condition: str = Field(pattern="^[ABCDabcd]$")
    limit: int | None = Field(default=None, ge=1, le=500)
    dataset: str = Field(default="project", pattern="^(project|medquad|pubmedqa)$")


_eval_lock = threading.Lock()


@router.post("/eval/run")
def start_eval(body: EvalIn):
    from app.evaluation.runner import run_evaluation

    if not _eval_lock.acquire(blocking=False):
        raise HTTPException(409, "An evaluation is already running")

    def work():
        try:
            run_evaluation(body.condition, limit=body.limit, dataset=body.dataset, log=lambda *_: None)
        finally:
            _eval_lock.release()

    threading.Thread(target=work, daemon=True).start()
    return {"started": True, "condition": body.condition.upper()}


@router.get("/eval/runs")
def eval_runs(db: Session = Depends(get_db)):
    rows = db.scalars(select(EvalRun).order_by(EvalRun.started_at.desc()).limit(50)).all()
    done = {r.id: db.scalar(select(func.count()).select_from(EvalResult).where(EvalResult.eval_run_id == r.id)) for r in rows}
    return [{"id": r.id, "condition": r.condition, "status": r.status, "llm_provider": r.llm_provider, "llm_model": r.llm_model,
             "config": r.config, "summary": r.summary, "completed_questions": done[r.id], "started_at": r.started_at,
             "finished_at": r.finished_at} for r in rows]


@router.get("/eval/runs/{eval_run_id}")
def eval_run_detail(eval_run_id: int, db: Session = Depends(get_db)):
    r = db.get(EvalRun, eval_run_id)
    if not r:
        raise HTTPException(404)
    results = db.execute(select(EvalResult, EvalQuestion.question).join(EvalQuestion, EvalQuestion.id == EvalResult.question_id)
                         .where(EvalResult.eval_run_id == eval_run_id)).all()
    return {"id": r.id, "condition": r.condition, "summary": r.summary, "status": r.status,
            "results": [{"question": q, "run_id": res.run_id, "metrics": res.metrics} for res, q in results]}


# ---------------- ingestion ----------------
@router.post("/ingest/upload")
async def ingest_upload(file: UploadFile = File(...), title: str = Form(...), system: str = Form(...),
                        evidence_type: str = Form(...), evidence_level: str = Form(...), authors: str | None = Form(None),
                        year: int | None = Form(None), url: str | None = Form(None)):
    from app.ingest.documents import ingest_document

    content = await file.read()
    if len(content) > 25 * 1024 * 1024:
        raise HTTPException(413, "File larger than 25 MB")
    return ingest_document(filename=file.filename or "upload.txt", content=content, title=title, system=system,
                           evidence_type=evidence_type, evidence_level=evidence_level, authors=authors, year=year, url=url)


class PubMedIn(BaseModel):
    query: str
    treatment: str
    system: str = Field(pattern="^(ayurveda|modern)$")
    condition: str | None = None
    retmax: int = Field(default=5, ge=1, le=20)


@router.post("/ingest/pubmed")
def ingest_pubmed(body: PubMedIn, db: Session = Depends(get_db)):
    from app.db.postgres import session_scope
    from app.ingest.indexer import LIVE_INDEX_LIMIT, index_pending
    from app.ingest.seed import Seeder
    from app.services import pubmed

    ent = db.scalar(select(Entity).where(func.lower(Entity.canonical_name) == body.treatment.lower()))
    seeder = Seeder(log=lambda *_: None)
    if body.condition:
        cond = db.scalar(select(Entity).where(Entity.entity_type == "condition", func.lower(Entity.canonical_name) == body.condition.lower()))
        if cond:
            seeder.ids[("condition", cond.canonical_name)] = cond.id
    recs = pubmed.fetch(pubmed.search(body.query + " AND hasabstract", retmax=body.retmax))
    added = []
    with session_scope() as s:
        for rec in recs:
            ev = seeder._add_pubmed(s, rec, treatment=ent.canonical_name if ent else body.treatment, system=body.system,
                                    treatment_eid=ent.id if ent else None, condition=body.condition)
            if ev:
                added.append(ev)
    index_pending(lambda *_: None, limit=LIVE_INDEX_LIMIT)
    return {"found": len(recs), "added": added}
