# AyurEvidence

**Evidence-Grounded Multi-Agent AI for Comparative Analysis of Ayurveda and Modern Medicine**
Technical Seminar · Group G9 · Dept. of CSE · Guide: Prof. Nikhilesh P Mankar

A research prototype that retrieves Ayurveda and modern-medicine evidence **separately**, normalises both into one
**Evidence Schema**, surfaces **safety / pharmacovigilance** signals, synthesises a comparative report with an
**evidence ID on every claim**, and runs an **independent verifier** that sees only the claim and its cited evidence.
It is not a diagnostic or prescribing tool.

---

## 1. Architecture: slide → code

| Seminar layer | Implementation |
|---|---|
| 1 · Presentation (React + Vite) | `frontend/`: Ask, Evidence explorer, Knowledge graph, Prakriti analytics, Evaluation A–D, Data & ingestion |
| 2 · API & orchestration (FastAPI + LangGraph) | `backend/app/main.py`, `app/api/routes.py`, `app/agents/pipeline.py` |
| Query/Intent agent | `app/agents/intent.py`: rule-based intent (symptom / comparative / safety / analysis / general), spaCy terminology normalisation incl. Hindi lay terms, embedding fallback to the nearest condition, emergency red-flag detection, graph-based routing |
| Symptom questions ("I have a fever, what should I do?") | MedlinePlus (NLM) guidance as `clinical_guidance` evidence (`app/services/medlineplus.py`, `app/ingest/guidance.py`), fetched live for unseen symptoms. The report shows general guidance, then Ayurvedic options (traditional vs clinical evidence), then modern options, safety, and a "When to see a doctor" panel. No dosing advice |
| Ayurveda Evidence agent | `app/agents/evidence.py::ayurveda_node`: Qdrant (system=ayurveda) + Neo4j graph facts |
| Modern Medicine Evidence agent | `evidence.py::modern_node`: Qdrant (system=modern) + live openFDA label lookup |
| Evidence Retrieval agent | `evidence.py::merge_node`: dedupe by `evidence_id`, BGE cross-encoder rerank, per-system quota |
| Safety / PV agent | `evidence.py::safety_node`: ADR / interaction / contraindication evidence + interaction warnings |
| Evidence Normalization agent | `evidence.py::normalize_node`: fixed 15-field Evidence Schema |
| Data Analysis agent | `app/analysis/prakriti.py`: χ² + Cramér's V, LR / RF / XGBoost |
| Synthesis agent (no tools) | `app/agents/synthesis.py`: LLM JSON report or offline extractive fallback |
| Independent Evidence Verifier | `app/agents/verifier.py`: sees claim + cited evidence only; one retry on failure |
| 4 · Knowledge & data layer | PostgreSQL + Qdrant + Neo4j (below); ingestion in `app/ingest/` |
| 5 · AI/NLP tooling | Groq / Gemini (`app/services/llm.py`), fastembed BGE embeddings + cross-encoder, spaCy, scikit-learn, XGBoost |
| 7 · Evaluation (conditions A–D) | `app/evaluation/`: metrics incl. **correct-but-ungrounded rate** |

```
            ┌─> Ayurveda Evidence ─┐
 Intent ────┤                      ├─> Retrieval merge → Safety/PV → Normalize → Synthesis → Verifier ─┐
            └─> Modern Evidence  ──┘                                             ^── one retry ───────┘
      └─> Data Analysis (Prakriti questions)                                                 → Report
```

## 2. Databases and how they map

Three databases, each doing what it is best at, joined by shared keys:

| Store | Holds | Join key |
|---|---|---|
| **PostgreSQL 17**: system of record | sources, passages, terminology, **evidence_items (Evidence Schema)**, safety signals, agent runs/steps, claims, verdicts, Prakriti records, evaluation questions/runs/results | — |
| **Qdrant 1.19**: vector search | one 384-d BGE vector per passage, payload filters `system`, `evidence_type`, `entity_ids`, `evidence_ids` | point id = `passages.id` |
| **Neo4j 5.26**: knowledge graph | Plant, Formulation, Phytochemical, Condition, Drug, AdverseEffect, Dosha, Evidence nodes | node `eid` = `entities.id`; `Evidence.evidence_id` = `evidence_items.evidence_id` |

```mermaid
erDiagram
    sources ||--o{ passages : "chunked into"
    sources ||--o{ evidence_items : "cited by"
    passages ||--o{ evidence_items : "text of"
    entities ||--o{ entity_synonyms : "known as"
    entities ||--o{ evidence_items : "treatment / condition"
    entities ||--o{ safety_signals : "has"
    evidence_items ||--o{ safety_signals : "documents"
    agent_runs ||--o{ agent_steps : "trace"
    agent_runs ||--o{ run_evidence : "retrieved"
    evidence_items ||--o{ run_evidence : ""
    agent_runs ||--o{ claims : "produced"
    claims ||--|| claim_verdicts : "verified as"
    eval_runs ||--o{ eval_results : ""
    eval_questions ||--o{ eval_results : ""
    eval_runs ||--o{ agent_runs : "executes"
```

**Evidence Schema** (`evidence_items`): `evidence_id, treatment, system, intended_use, benefit, adverse_effect,
contraindication, interaction, evidence_type, evidence_level, source, citation, page_section, confidence`, with
`evidence_type ∈ {traditional_claim, modern_clinical_evidence, review_evidence, regulatory_label, pharmacovigilance}`.
`system` is the treatment's system, so an RCT on Ashwagandha is `system=ayurveda, evidence_type=modern_clinical_evidence`.
That distinction is what the project compares.

**Graph relationships:** `CONTAINS`, `HAS_CONSTITUENT`, `TRADITIONALLY_USED_FOR`, `STUDIED_FOR {evidence_count}`,
`INDICATED_FOR`, `HAS_ADVERSE_EVENT {reports, database}`, `INTERACTS_WITH {effect}`, `PACIFIES`, `(Evidence)-[:ABOUT]->(entity)`.

## 3. Data sources, and what is real

| Data | Status |
|---|---|
| PubMed abstracts (NCBI E-utilities) | **Real.** Fetched by the seeder; IDs are `PM-<PMID>`. Publication type → evidence type/level |
| FDA drug labels (openFDA) | **Real.** IDs are `FDA-<DRUG>-IND/ADR/CI/DDI/BOX/WARN` |
| FAERS / CAERS adverse-event counts (openFDA) | **Real** report counts (`PV-FAERS-*`, `PV-CAERS-*`); counts ≠ incidence |
| MedlinePlus health-topic summaries (NLM) | **Real**, public domain (`MLP-<CONDITION>`); patient guidance and red flags for symptom questions |
| Ayurveda traditional claims | **Seed summaries** written for the prototype, stored as `curation_status = seed_unverified`. **The team must verify them** against the Ayurvedic Pharmacopoeia of India / classical texts, or replace them by uploading the source documents. A cross-check against IMPPAT 2.0 (§3.2) helps prioritise that review but does not replace it |
| Terminology (Sanskrit / Latin / English) and graph facts | Curated seed in `backend/data/seed/knowledge.json`; review before reporting |
| Prakriti200 | Not publicly downloadable when this was built. A **synthetic demo set** (`is_synthetic = true`) is used until you import the real CSV |
| Evaluation gold labels | **Auto-drafted** (`annotation_status = auto_draft`). Review them on the Evaluation page before reporting results |
| Bulk datasets (PubMed bulk, IMPPAT 2.0, SIDER 4.1, MedQuAD, PubMedQA) | **Real**, public and citeable; see §3.1. Each import is logged in `dataset_imports` with URL, licence and citation, and listed on the Data page |

### 3.1 Bulk corpus: sources, licences and sizes

These importers grow the corpus from about 270 seed evidence items to tens of thousands. Every row comes from the named
public source with its own identifier. Nothing is synthesised. Raw downloads are cached in `backend/data/raw/<dataset>/`
and are not redistributed.

| Source | What is imported | Licence | Full size | Command |
|---|---|---|---|---|
| **PubMed** via NCBI E-utilities | abstracts as `PM-<PMID>` evidence (title+abstract passage, `benefit_sentence`, publication type → evidence type/level; articles with no trial/review type are `clinical_study` only with a human-study cue, otherwise `preclinical` (animal / lab) or `unclassified`) | NLM [terms of use](https://www.ncbi.nlm.nih.gov/home/about/policies/); abstracts remain under their publishers' copyright. Stored for non-commercial research retrieval and always cited by PMID | `Ayurveda[tiab] OR Ayurvedic[tiab]` ≈ 7.4k · herb queries (e.g. curcumin ≈ 30k) · `(herbal medicine[mh] OR plant extracts[mh]) AND randomized controlled trial[pt]` ≈ 9.4k (English, with abstract) | `python -m scripts.bulk_pubmed --preset ayurveda herbs herbal_rct [--cap N] [--cap-per-query N]` |
| **IMPPAT 2.0** ([cb.imsc.res.in/imppat](https://cb.imsc.res.in/imppat/)) | 4,154 Indian medicinal plants → `plant` entities (Latin synonyms and unambiguous common names as synonyms; `system = ayurveda` only for the 1,328 plants IMPPAT lists under Ayurveda), 18,314 phytochemicals, 1,298 therapeutic-use terms (33 link to existing conditions, the rest become `therapeutic_use` entities). Neo4j gets 130,531 `HAS_CONSTITUENT {parts}` and 63,737 `TRADITIONALLY_USED_FOR {imppat: true}` edges | **CC BY-NC-ND 4.0**: non-commercial use with attribution; do not publish modified copies of the dataset. Cite Vivek-Ananth et al., *ACS Omega* 2023;8:8827 | ≈ 32 MB (4 TSVs) | `python -m scripts.import_imppat [--ayurveda-only]` |
| **SIDER 4.1** ([sideeffects.embl.de](http://sideeffects.embl.de/)) | label-derived side effects (MedDRA preferred terms, frequencies where the label states them, placebo arms excluded) for every drug we hold → `SIDER-<DRUG>` evidence, `safety_signals`, Neo4j `HAS_ADVERSE_EVENT {sider: true}` | **CC BY-SA 4.0**: attribution, and share-alike for redistributed derivatives. Cite Kuhn et al., *NAR* 2016;44:D1075 | 1,430 drugs, 145,321 drug–PT pairs (≈ 4.4 MB gzipped) | `python -m scripts.import_sider` |
| **MedQuAD** ([github.com/abachaa/MedQuAD](https://github.com/abachaa/MedQuAD)) | QA pairs from 12 NIH sites → `eval_questions` (`dataset = medquad`; reference answer in `gold_answer`, first sentences in `gold_facts`, source URL and qtype in `source_ref`) | **CC BY 4.0**. Cite Ben Abacha & Demner-Fushman, *BMC Bioinformatics* 2019;20:511 | 47,457 pairs; answers were removed upstream from 3 MedlinePlus subsets (A.D.A.M., Drugs, Herbs), and those rows are `no_gold_answer` | `python -m scripts.import_evalsets --only medquad` |
| **PubMedQA PQA-L** ([github.com/pubmedqa/pubmedqa](https://github.com/pubmedqa/pubmedqa)) | the 1,000 expert-labelled yes/no/maybe questions → `eval_questions` (`dataset = pubmedqa`, `gold_evidence_ids = [PM-<pmid>]` once that abstract is in the corpus) | **MIT**. Cite Jin et al., EMNLP 2019 | 1,000 questions (2.6 MB JSON) | `python -m scripts.import_evalsets --only pubmedqa` |

Recommended order: `import_imppat` (so PubMed records can be mapped to IMPPAT plants), `import_sider`,
`bulk_pubmed`, then `import_evalsets` (links PubMedQA questions to abstracts already in the corpus).

**How PubMed records are mapped.** Herb queries keep the queried herb as the treatment. For the `ayurveda` and
`herbal_rct` presets, the spaCy terminology picks the plant or formulation named in the title (else the abstract) and the
condition the same way. Ayurveda articles naming no known herb are stored as treatment *"Ayurveda (unspecified)"*
with no entity. Herbal RCTs whose herb is not an Ayurvedic plant (seed or IMPPAT) are **skipped and counted**, never
attributed to another herb. Retractions, errata, comments and editorials are excluded.

**Evidence levels and literature-mode matching.** Most bulk herb papers are laboratory, animal or chemistry studies,
and the newest records have no MeSH indexing yet. So an article without a trial, review or case-report publication type
becomes `clinical_study` only when its MeSH or text shows human subjects (patients, participants, placebo, cohort …),
`preclinical` for animal or lab cues (mice, rats, in vitro, cell lines, HPLC …), and `unclassified` otherwise. Neither
`preclinical` nor `unclassified` counts toward `STUDIED_FOR` edges, and the offline synthesizer names them as such.
When matching abstracts, the terminology ignores lay condition synonyms meant for patient questions ("stress",
"temperature", "gas", "cold", "thyroid" …), masks false friends ("oxidative stress", "gas chromatography",
"room temperature"), and never matches IMPPAT therapeutic-use terms ("disease", "chronic") in text.

**Resumable and CPU-friendly.** PMIDs already in `sources` are skipped before fetching, efetch runs in POSTed batches of
200 at ≤ 3 req/s (10/s with `NCBI_API_KEY`), and queries above PubMed's 10k-ID ceiling are split by publication year.
Qdrant indexing runs in committed batches (`INDEX_BATCH_SIZE`, default 128; `EMBED_BATCH_SIZE`, default 16) and logs
passages/s and ETA, so an interrupted run resumes with `python -m scripts.index_pending`. On this 8 GB laptop
bge-small embeds about **3 abstracts/s** whatever the ONNX thread count, against about 5–13 records/s for fetching. For
full-size imports, fetch with `--no-index` and run `index_pending` overnight (≈ 1 h per 10k abstracts). Request-time indexing
(live openFDA/PubMed lookups) is capped at the newest 200 passages, so a backlog never stalls a query.

**Evaluation sets stay separate.** The runner and the Evaluation page use `dataset = project` by default. Imported
sets run explicitly, using only questions that ship a reference answer:
`python -m scripts.run_eval --conditions D --dataset pubmedqa --limit 50`.

**Capped sample run (2026-10-18)**, as now shown on the Data page:

| | Before | After |
|---|---|---|
| Evidence items | 316 | **2,336** (2,136 PubMed, 20 SIDER) |
| Qdrant vectors | 290 | **2,310** |
| Terminology entities | 219 | **24,808** (4,153 plants, 18,322 phytochemicals, 1,265 therapeutic uses, 1,020 adverse effects) |
| Safety signals | 352 | **3,601** (+3,249 SIDER) |
| Neo4j relationships | not recorded | **≈ 207k** (130,534 HAS_CONSTITUENT, 62,824 TRADITIONALLY_USED_FOR, 3,451 HAS_ADVERSE_EVENT, 10,688 ABOUT, 111 STUDIED_FOR) |
| Evaluation questions | 57 | **44,506** (57 project, 43,449 MedQuAD of which 12,953 have a reference answer, 1,000 PubMedQA) |

PubMed command: `bulk_pubmed --preset ayurveda herbal_rct herbs --cap 2000 --cap-per-query 100` (newest 100 per query).
It added 2,000 abstracts: 100 Ayurveda (47 name no known herb, so the treatment is "Ayurveda (unspecified)"), 28
Ayurvedic-herb RCTs (70 trials on other herbs skipped), and up to 100 per seed herb. 14 retractions/errata/comments were
excluded. Levels: 1,159 preclinical, 287 unclassified, 266 narrative review, 123 RCT, 76 clinical study, 68
meta-analysis, 62 systematic review, 57 case report, 38 observational. That is typical of herb literature, and it is why
the level matters. Fetching took 459 s; embedding ran at ≈ 2 passages/s. Full sizes with the English + abstract filter:
Ayurveda 6,855 · Ayurvedic-herb RCT pool 6,890 · curcumin/turmeric 31,092 · all presets ≈ 74k IDs before overlap.
A spot check of 20 sampled `clinical_study` titles found about 17 genuine human studies. The design classifier is a
heuristic, so review levels before reporting.

### 3.2 Seed traditional claims vs IMPPAT 2.0

`python -m scripts.check_traditional_claims` compares each of the 48 seed claims ("<plant> is traditionally
described for <condition>") with the therapeutic uses IMPPAT 2.0 lists for that plant. Results go to the
`claim_crosschecks` table and appear on the Data page, in the evidence drawer, and at `GET /api/claims/crosscheck`.

* **Explicit matching only.** `TERM_MAP` in `backend/app/ingest/claim_check.py` is a hand-reviewed list of IMPPAT
  terms per condition, in two tiers. *Direct* means IMPPAT names the same condition (e.g. *sleeplessness/insomnia*).
  *Related* means only a pharmacological action or a neighbouring condition (e.g. *hypoglycemic agents*, *dysentery*).
  Direction-ambiguous or over-broad terms are left out: *lactation*, *stress, physiological*, *mental disorders*. The
  script warns if a map term disappears from IMPPAT's vocabulary.
* **Result (map version 2026-10-18).** 41 claims corroborated, 3 related only (Haridra and Shunthi for
  osteoarthritis list only *arthritis* or *antirheumatic agents*; Tulsi for anxiety lists only *anti-anxiety agents*),
  3 formulations (Triphala and Trikatu are not single plants, so their constituents' IMPPAT uses are shown for
  information), and 1 claim with no specific use (Rasa Shastra).
* **Read with care.** IMPPAT lists most seed herbs for many conditions: *breadth*, the number of our 22 conditions it
  lists directly, ranges from 7 (Maricha) to 15 (Amalaki, Guggulu). Agreement is weak evidence, and IMPPAT itself
  aggregates secondary literature. The check therefore **never changes `curation_status`**. Claims stay
  `seed_unverified` until the team checks them against the Ayurvedic Pharmacopoeia of India.

## 4. Running it

Prerequisites already on this machine: Python 3.13, Node 24, Java (Neo4j runs on Java 26 with a warning; 17/21 is officially supported).

```powershell
powershell -ExecutionPolicy Bypass -File start-all.ps1     # databases + API + UI
```

or step by step:

```powershell
powershell -ExecutionPolicy Bypass -File infra\start-databases.ps1
cd backend;  .\.venv\Scripts\python -m uvicorn app.main:app --port 8000      # http://localhost:8000/docs
cd frontend; npm run dev                                                     # http://localhost:5173
```

* **Databases**: portable builds live in `infra/local/` (git-ignored): PostgreSQL `localhost:5432` (user `ayur`),
  Qdrant `localhost:6333` (dashboard `/dashboard`), Neo4j bolt `localhost:7687`, browser `http://localhost:7474`
  (user `neo4j`). Credentials are local-dev values in `.env`.
* **Docker alternative**: `docker compose up -d` uses `docker-compose.yml` (same ports and credentials). Docker
  Compose pins PostgreSQL 16, Qdrant 1.12.4, and Neo4j 5.24; the portable local stack may use different versions.
  Docker Desktop on this laptop currently crashes on a stale socket file, so the portable install is the default here.
* **LLM**: `.env` ships with `LLM_PROVIDER=offline`, which runs an extractive synthesizer and a heuristic verifier, so
  everything works without a key. For real LLM runs, set `LLM_PROVIDER=groq` and `GROQ_API_KEY=…` (free tier at
  console.groq.com), or `gemini` + `GEMINI_API_KEY`.

### Seeding and maintenance

```powershell
cd backend
.\.venv\Scripts\python -m scripts.seed_all              # idempotent; needs internet (PubMed, openFDA, HF models)
.\.venv\Scripts\python -m scripts.seed_all --reset      # wipe all three stores and reseed
.\.venv\Scripts\python -m scripts.import_prakriti data\raw\prakriti200.csv --dataset prakriti200 --label-column dosha
.\.venv\Scripts\python -m scripts.import_imppat                   # bulk sources, see §3.1
.\.venv\Scripts\python -m scripts.import_sider
.\.venv\Scripts\python -m scripts.bulk_pubmed --preset ayurveda herbal_rct herbs --cap 2000 --cap-per-query 100
.\.venv\Scripts\python -m scripts.import_evalsets
.\.venv\Scripts\python -m scripts.index_pending                   # embed passages left un-indexed
.\.venv\Scripts\python -m scripts.check_traditional_claims          # seed claims vs IMPPAT (§3.2)
.\.venv\Scripts\python -m scripts.run_eval --conditions A B C D --limit 10
.\.venv\Scripts\python -m pytest -q
```

### Tests

Run the backend tests from the `backend/` directory:

```powershell
python -m pytest -q
```

## 5. Evaluation metrics

`retrieval precision/recall`, `citation precision/recall`, `claim support rate`, `hallucination rate`,
**`correct-but-ungrounded rate`** (a claim that matches a gold fact but is *not* supported by the evidence it cites),
`evidence-classification accuracy`, `adverse-effect recall/F1`, `latency`, `tokens`, `verifier retries`.

Use a **different (ideally larger) model as the evaluation judge** than the in-pipeline verifier, so condition D is
not graded by its own verifier. The default judge is the heuristic verifier.

## 6. Project layout

```
backend/
  app/agents/       intent, evidence agents, synthesis, verifier, LangGraph pipeline
  app/db/           SQLAlchemy models (PostgreSQL), Qdrant store, Neo4j store
  app/ingest/       chunking, document ingestion, seeder, indexer
  app/services/     PubMed, openFDA, LLM providers, embeddings, terminology, persistence
  app/analysis/     Prakriti analytics (Data Analysis agent)
  app/evaluation/   metrics + runner for conditions A–D
  data/seed/        curated terminology + graph seed (knowledge.json)
  tests/            database-independent backend unit tests
  scripts/          seed_all, run_eval, import_prakriti, bulk_pubmed, import_imppat, import_sider,
                    import_evalsets, index_pending, check_traditional_claims
  data/raw/         cached bulk downloads (IMPPAT, SIDER, MedQuAD, PubMedQA); not redistributed
frontend/src/       React pages + API client
infra/              start/stop scripts; local/ holds the portable databases (git-ignored)
docker-compose.yml  same stack via Docker
```
