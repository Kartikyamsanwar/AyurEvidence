"""PostgreSQL schema.

Maps the seminar's layers onto tables:

  Knowledge & Data layer   -> sources, passages, entities, entity_synonyms
  Evidence Schema (layer 6)-> evidence_items   (one row per schema-conformant evidence record)
  Safety / PV agent        -> safety_signals
  Agent orchestration      -> agent_runs, agent_steps, run_evidence
  Synthesis + Verifier     -> claims, claim_verdicts
  Data Analysis agent      -> prakriti_records
  Evaluation layer (A-D)   -> eval_questions, eval_runs, eval_results

Vectors live in Qdrant (point id == passages.id) and the knowledge graph in Neo4j
(node key == entities.id), so every store joins back to these tables.
"""

import uuid
from datetime import datetime

from sqlalchemy import (
    ARRAY,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.postgres import Base

# Controlled vocabularies (kept as plain strings so the team can extend them without migrations)
SYSTEMS = ("ayurveda", "modern")
EVIDENCE_TYPES = (
    "traditional_claim",         # classical text / pharmacopoeia statement
    "modern_clinical_evidence",  # RCT / clinical study (on either system's treatment)
    "review_evidence",           # systematic review / meta-analysis / narrative review
    "regulatory_label",          # FDA label section
    "pharmacovigilance",         # spontaneous reports, PV studies
    "clinical_guidance",         # patient-facing guidance from a health authority (MedlinePlus / NLM)
)
EVIDENCE_LEVELS = (
    "classical_text", "pharmacopoeia", "systematic_review", "meta_analysis", "rct",
    "clinical_study", "observational", "case_report", "narrative_review", "regulatory_label",
    "spontaneous_reports", "preclinical", "patient_guideline",
    "unclassified",  # bulk PubMed: no trial/review type and no human- or animal-study cue (chemistry, formulation, …)
)
VERDICTS = ("SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED")


def _uuid() -> str:
    return str(uuid.uuid4())


class Source(Base):
    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_type: Mapped[str] = mapped_column(String(40), index=True)  # pubmed_article | fda_label | faers | caers | pharmacopoeia | classical_text | uploaded_doc | dataset
    system: Mapped[str] = mapped_column(String(20), index=True)
    title: Mapped[str] = mapped_column(Text)
    authors: Mapped[str | None] = mapped_column(Text)
    year: Mapped[int | None] = mapped_column(Integer)
    journal: Mapped[str | None] = mapped_column(Text)
    doi: Mapped[str | None] = mapped_column(String(200))
    pmid: Mapped[str | None] = mapped_column(String(20), unique=True)
    external_id: Mapped[str | None] = mapped_column(String(200), unique=True)  # e.g. FDA set_id, file hash
    url: Mapped[str | None] = mapped_column(Text)
    publication_types: Mapped[list[str] | None] = mapped_column(ARRAY(String))
    curation_status: Mapped[str] = mapped_column(String(30), default="fetched")  # fetched | seed_unverified | verified
    license_note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    passages: Mapped[list["Passage"]] = relationship(back_populates="source", cascade="all, delete-orphan")


class Passage(Base):
    """A retrievable chunk of a source. Its id is also the Qdrant point id."""

    __tablename__ = "passages"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    chunk_index: Mapped[int] = mapped_column(Integer, default=0)
    section: Mapped[str | None] = mapped_column(String(200))  # page / label section / abstract part
    text: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer, default=0)
    embedded: Mapped[bool] = mapped_column(Boolean, default=False)

    source: Mapped[Source] = relationship(back_populates="passages")


class Entity(Base):
    """Canonical terminology node (plant, formulation, drug, condition, ...). Also the Neo4j node key."""

    __tablename__ = "entities"
    __table_args__ = (UniqueConstraint("entity_type", "canonical_name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    entity_type: Mapped[str] = mapped_column(String(30), index=True)  # plant | formulation | phytochemical | condition | drug | adverse_effect | dosha
    canonical_name: Mapped[str] = mapped_column(String(200), index=True)
    system: Mapped[str | None] = mapped_column(String(20))
    latin_name: Mapped[str | None] = mapped_column(String(200))
    sanskrit_name: Mapped[str | None] = mapped_column(String(200))
    description: Mapped[str | None] = mapped_column(Text)
    attributes: Mapped[dict] = mapped_column(JSONB, default=dict)

    synonyms: Mapped[list["EntitySynonym"]] = relationship(back_populates="entity", cascade="all, delete-orphan")


class EntitySynonym(Base):
    __tablename__ = "entity_synonyms"
    __table_args__ = (UniqueConstraint("entity_id", "synonym"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    entity_id: Mapped[int] = mapped_column(ForeignKey("entities.id", ondelete="CASCADE"), index=True)
    synonym: Mapped[str] = mapped_column(String(200), index=True)
    language: Mapped[str] = mapped_column(String(20), default="en")  # en | sa (Sanskrit) | la (Latin) | hi

    entity: Mapped[Entity] = relationship(back_populates="synonyms")


class EvidenceItem(Base):
    """The fixed Evidence Schema from the seminar (slide: '6. Evidence Schema')."""

    __tablename__ = "evidence_items"

    evidence_id: Mapped[str] = mapped_column(String(60), primary_key=True)  # stable, human-readable: AYU-…, PM-…, FDA-…, PV-…
    treatment: Mapped[str] = mapped_column(String(200), index=True)
    treatment_entity_id: Mapped[int | None] = mapped_column(ForeignKey("entities.id"), index=True)
    system: Mapped[str] = mapped_column(String(20), index=True)
    intended_use: Mapped[str | None] = mapped_column(String(300))
    condition_entity_id: Mapped[int | None] = mapped_column(ForeignKey("entities.id"), index=True)
    benefit: Mapped[str | None] = mapped_column(Text)
    adverse_effect: Mapped[str | None] = mapped_column(Text)
    contraindication: Mapped[str | None] = mapped_column(Text)
    interaction: Mapped[str | None] = mapped_column(Text)
    evidence_type: Mapped[str] = mapped_column(String(40), index=True)
    evidence_level: Mapped[str] = mapped_column(String(40))
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), index=True)
    passage_id: Mapped[str | None] = mapped_column(ForeignKey("passages.id", ondelete="SET NULL"))
    citation: Mapped[str] = mapped_column(Text)
    page_section: Mapped[str | None] = mapped_column(String(200))
    confidence: Mapped[float] = mapped_column(Float, default=0.5)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    source: Mapped[Source] = relationship()
    passage: Mapped[Passage | None] = relationship()


class SafetySignal(Base):
    __tablename__ = "safety_signals"

    id: Mapped[int] = mapped_column(primary_key=True)
    entity_id: Mapped[int] = mapped_column(ForeignKey("entities.id", ondelete="CASCADE"), index=True)
    signal_type: Mapped[str] = mapped_column(String(30))  # adverse_event | interaction | contraindication | contamination
    event: Mapped[str] = mapped_column(String(300))
    other_entity_id: Mapped[int | None] = mapped_column(ForeignKey("entities.id"))  # interacting drug, if any
    report_count: Mapped[int | None] = mapped_column(Integer)
    severity: Mapped[str | None] = mapped_column(String(30))
    evidence_id: Mapped[str | None] = mapped_column(ForeignKey("evidence_items.evidence_id", ondelete="SET NULL"))
    source_id: Mapped[int | None] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"))
    details: Mapped[dict] = mapped_column(JSONB, default=dict)


class AgentRun(Base):
    __tablename__ = "agent_runs"

    id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True, default=_uuid)
    query_text: Mapped[str] = mapped_column(Text)
    condition: Mapped[str] = mapped_column(String(2), default="D")  # A | B | C | D
    intent: Mapped[str | None] = mapped_column(String(40))
    entities: Mapped[dict] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="running")
    report: Mapped[dict] = mapped_column(JSONB, default=dict)
    llm_provider: Mapped[str | None] = mapped_column(String(30))
    llm_model: Mapped[str | None] = mapped_column(String(100))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    retries: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    eval_run_id: Mapped[int | None] = mapped_column(ForeignKey("eval_runs.id", ondelete="SET NULL"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)

    steps: Mapped[list["AgentStep"]] = relationship(cascade="all, delete-orphan", order_by="AgentStep.step_order")
    claims: Mapped[list["Claim"]] = relationship(cascade="all, delete-orphan")


class AgentStep(Base):
    __tablename__ = "agent_steps"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True)
    step_order: Mapped[int] = mapped_column(Integer)
    agent: Mapped[str] = mapped_column(String(60))
    summary: Mapped[str | None] = mapped_column(Text)
    output: Mapped[dict] = mapped_column(JSONB, default=dict)
    latency_ms: Mapped[int] = mapped_column(Integer, default=0)
    tokens: Mapped[int] = mapped_column(Integer, default=0)


class RunEvidence(Base):
    __tablename__ = "run_evidence"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True)
    evidence_id: Mapped[str] = mapped_column(ForeignKey("evidence_items.evidence_id", ondelete="CASCADE"))
    rank: Mapped[int] = mapped_column(Integer)
    retrieved_by: Mapped[str] = mapped_column(String(40))
    retrieval_score: Mapped[float | None] = mapped_column(Float)
    rerank_score: Mapped[float | None] = mapped_column(Float)
    safety_flag: Mapped[bool] = mapped_column(Boolean, default=False)


class Claim(Base):
    __tablename__ = "claims"

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("agent_runs.id", ondelete="CASCADE"), index=True)
    attempt: Mapped[int] = mapped_column(Integer, default=1)
    claim_order: Mapped[int] = mapped_column(Integer, default=0)
    section: Mapped[str | None] = mapped_column(String(40))  # ayurveda | modern | safety | comparison
    text: Mapped[str] = mapped_column(Text)
    label: Mapped[str | None] = mapped_column(String(40))  # evidence_type the synthesizer assigned
    cited_evidence_ids: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    is_final: Mapped[bool] = mapped_column(Boolean, default=True)

    verdict: Mapped["ClaimVerdict | None"] = relationship(cascade="all, delete-orphan", uselist=False)


class ClaimVerdict(Base):
    __tablename__ = "claim_verdicts"

    id: Mapped[int] = mapped_column(primary_key=True)
    claim_id: Mapped[int] = mapped_column(ForeignKey("claims.id", ondelete="CASCADE"), unique=True)
    verdict: Mapped[str] = mapped_column(String(20))
    failure_type: Mapped[str | None] = mapped_column(String(40))  # no_citation | fabricated_id | not_supported | overclaim | label_mismatch | contradicted
    support_score: Mapped[float | None] = mapped_column(Float)
    rationale: Mapped[str | None] = mapped_column(Text)
    verifier: Mapped[str] = mapped_column(String(120))  # llm:<model> | heuristic | heuristic (LLM verifier error: …)


class PrakritiRecord(Base):
    __tablename__ = "prakriti_records"

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset: Mapped[str] = mapped_column(String(40), index=True)  # prakriti200 | khatua | demo_synthetic
    subject_code: Mapped[str] = mapped_column(String(40))
    features: Mapped[dict] = mapped_column(JSONB)
    dosha_label: Mapped[str] = mapped_column(String(40), index=True)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, default=False)


class EvalQuestion(Base):
    __tablename__ = "eval_questions"

    id: Mapped[int] = mapped_column(primary_key=True)
    question: Mapped[str] = mapped_column(Text, unique=True)
    query_type: Mapped[str] = mapped_column(String(30))  # comparative | safety | general
    treatment_terms: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    condition_terms: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    gold_evidence_ids: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    gold_facts: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)  # short statements a correct answer should contain
    gold_adverse_effects: Mapped[list[str]] = mapped_column(ARRAY(String), default=list)
    annotation_status: Mapped[str] = mapped_column(String(20), default="auto_draft")  # auto_draft | team_reviewed | dataset_gold | no_gold_answer
    annotator: Mapped[str | None] = mapped_column(String(100))
    # project = questions drafted from our own corpus; medquad / pubmedqa = imported public QA sets (see source_ref)
    dataset: Mapped[str] = mapped_column(String(40), default="project", server_default="project", index=True)
    source_ref: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")  # url, original id, licence, citation
    gold_answer: Mapped[str | None] = mapped_column(Text)  # reference answer text shipped with the dataset


class ClaimCrosscheck(Base):
    """A seed traditional claim compared with an independent curated source (IMPPAT 2.0). Supporting information for
    the team's review only: it never changes sources.curation_status."""

    __tablename__ = "claim_crosschecks"

    evidence_id: Mapped[str] = mapped_column(ForeignKey("evidence_items.evidence_id", ondelete="CASCADE"), primary_key=True)
    reference: Mapped[str] = mapped_column(String(60), primary_key=True)  # e.g. "IMPPAT 2.0"
    status: Mapped[str] = mapped_column(String(40), index=True)  # corroborated | related_only | not_listed | plant_not_in_imppat | formulation_not_in_imppat | no_specific_use | unmapped_condition
    direct_terms: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    related_terms: Mapped[list[str]] = mapped_column(ARRAY(Text), default=list)
    details: Mapped[dict] = mapped_column(JSONB, default=dict)  # imppat ids, constituent info for formulations, map version
    checked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class DatasetImport(Base):
    """One row per bulk import (PubMed query, IMPPAT, SIDER, MedQuAD, PubMedQA): provenance + counts for the Data page."""

    __tablename__ = "dataset_imports"

    key: Mapped[str] = mapped_column(String(120), primary_key=True)  # e.g. imppat-2.0, sider-4.1, pubmed:<query>
    name: Mapped[str] = mapped_column(String(200))
    version: Mapped[str | None] = mapped_column(String(60))
    url: Mapped[str | None] = mapped_column(Text)
    licence: Mapped[str | None] = mapped_column(Text)
    citation: Mapped[str | None] = mapped_column(Text)
    counts: Mapped[dict] = mapped_column(JSONB, default=dict)
    notes: Mapped[str | None] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    condition: Mapped[str] = mapped_column(String(2))
    llm_provider: Mapped[str] = mapped_column(String(30))
    llm_model: Mapped[str | None] = mapped_column(String(100))
    config: Mapped[dict] = mapped_column(JSONB, default=dict)
    summary: Mapped[dict] = mapped_column(JSONB, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="running")
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class EvalResult(Base):
    __tablename__ = "eval_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    eval_run_id: Mapped[int] = mapped_column(ForeignKey("eval_runs.id", ondelete="CASCADE"), index=True)
    question_id: Mapped[int] = mapped_column(ForeignKey("eval_questions.id", ondelete="CASCADE"))
    run_id: Mapped[str | None] = mapped_column(ForeignKey("agent_runs.id", ondelete="SET NULL"))
    metrics: Mapped[dict] = mapped_column(JSONB, default=dict)
