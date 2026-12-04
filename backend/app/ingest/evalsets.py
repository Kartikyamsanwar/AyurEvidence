"""Public QA evaluation sets -> eval_questions (dataset = medquad | pubmedqa), each row keeping its source in source_ref.

MedQuAD   https://github.com/abachaa/MedQuAD — 47k QA pairs from 12 NIH websites. CC BY 4.0.
          Answers were removed upstream from 3 MedlinePlus subsets (A.D.A.M. encyclopedia, drugs, herbs & supplements)
          for copyright reasons; those questions are imported with annotation_status = no_gold_answer.
PubMedQA  https://github.com/pubmedqa/pubmedqa — PQA-L, the 1,000 expert-labelled yes/no/maybe questions
          (data/ori_pqal.json). MIT licence.

Imported questions never mix with the project's own question set: the evaluation runner and the Evaluation page use
dataset = "project" unless another dataset is requested explicitly.
"""

import json
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from app.db.models import EvalQuestion, EvidenceItem
from app.db.postgres import init_schema, session_scope
from app.ingest.chunking import split_sentences, truncate_words
from app.ingest.datasets import download, raw_dir, record_import

MEDQUAD_ZIP = "https://codeload.github.com/abachaa/MedQuAD/zip/refs/heads/master"
MEDQUAD_LICENCE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
MEDQUAD_CITATION = ("Ben Abacha A, Demner-Fushman D. A question-entailment approach to question answering. "
                    "BMC Bioinformatics 2019;20:511. doi:10.1186/s12859-019-3119-4")
PUBMEDQA_URL = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
PUBMEDQA_LICENCE = "MIT (https://github.com/pubmedqa/pubmedqa/blob/master/LICENSE)"
PUBMEDQA_CITATION = ("Jin Q, Dhingra B, Liu Z, Cohen WW, Lu X. PubMedQA: a dataset for biomedical research question "
                     "answering. EMNLP-IJCNLP 2019:2567-2577. doi:10.18653/v1/D19-1259")

SAFETY_QTYPES = {"side effects", "precautions", "interactions with medications", "interactions with herbs and supplements",
                 "interactions with foods", "contraindication", "severe reaction", "emergency or overdose", "overdose",
                 "forget a dose"}
DRUG_CATEGORIES = {"drug"}


def _txt(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


# ---------------- parsers (pure; unit-tested) ----------------
def parse_medquad_xml(xml: bytes | str, subset: str) -> list[dict]:
    root = ET.fromstring(xml)
    focus = _txt(root.find("Focus"))
    ann = root.find("FocusAnnotations")
    category = _txt(ann.find("Category")).lower() if ann is not None else ""
    group = _txt(ann.find("UMLS/SemanticGroup")) if ann is not None else ""
    cuis = [_txt(c) for c in ann.findall("UMLS/CUIs/CUI")] if ann is not None else []
    out = []
    for qa in root.findall("QAPairs/QAPair"):
        q = qa.find("Question")
        question = _txt(q)
        if not question:
            continue
        out.append({
            "qid": q.get("qid"), "qtype": (q.get("qtype") or "").lower(), "question": question,
            "answer": _txt(qa.find("Answer")) or None, "focus": focus, "category": category, "semantic_group": group,
            "cuis": cuis, "subset": subset, "document_id": root.get("id"), "source": root.get("source"),
            "url": root.get("url"),
        })
    return out


def medquad_row(r: dict) -> dict:
    is_drug = r["category"] in DRUG_CATEGORIES or "Drugs" in r["subset"] or "Herbs" in r["subset"]
    return {
        "question": r["question"], "dataset": "medquad",
        "query_type": "safety" if r["qtype"] in SAFETY_QTYPES else "general",
        "treatment_terms": [r["focus"]] if is_drug and r["focus"] else [],
        "condition_terms": [r["focus"]] if not is_drug and r["focus"] else [],
        "gold_evidence_ids": [], "gold_adverse_effects": [],
        "gold_facts": [truncate_words(x, 60) for x in split_sentences(r["answer"])[:3]] if r["answer"] else [],
        "gold_answer": r["answer"],
        "annotation_status": "dataset_gold" if r["answer"] else "no_gold_answer",
        "annotator": "MedQuAD (NIH websites)",
        "source_ref": {"dataset": "MedQuAD", "subset": r["subset"], "document_id": r["document_id"], "qid": r["qid"],
                       "qtype": r["qtype"], "focus": r["focus"], "umls_cuis": r["cuis"], "url": r["url"],
                       "licence": MEDQUAD_LICENCE, "citation": MEDQUAD_CITATION},
    }


def _as_list(v) -> list:
    if isinstance(v, list):
        return v
    return [v] if v else []


def parse_pubmedqa(data: dict) -> list[dict]:
    out = []
    for pmid, r in data.items():
        out.append({
            "pmid": str(pmid), "question": " ".join(r["QUESTION"].split()), "decision": r["final_decision"],
            "long_answer": " ".join((r.get("LONG_ANSWER") or "").split()), "contexts": _as_list(r.get("CONTEXTS")),
            "context_labels": _as_list(r.get("LABELS")), "meshes": _as_list(r.get("MESHES")), "year": r.get("YEAR"),
        })
    return out


def pubmedqa_row(r: dict, have_evidence: bool) -> dict:
    return {
        "question": r["question"], "dataset": "pubmedqa", "query_type": "yes_no",
        "treatment_terms": [], "condition_terms": [], "gold_adverse_effects": [],
        "gold_evidence_ids": [f"PM-{r['pmid']}"] if have_evidence else [],
        "gold_facts": [r["long_answer"]] if r["long_answer"] else [],
        "gold_answer": f"{r['decision']}. {r['long_answer']}".strip(),
        "annotation_status": "dataset_gold", "annotator": "PubMedQA PQA-L (expert labelled)",
        "source_ref": {"dataset": "PubMedQA", "subset": "PQA-L", "pmid": r["pmid"], "final_decision": r["decision"],
                       "url": f"https://pubmed.ncbi.nlm.nih.gov/{r['pmid']}/", "year": r["year"], "meshes": r["meshes"],
                       "contexts": r["contexts"], "context_labels": r["context_labels"],
                       "licence": PUBMEDQA_LICENCE, "citation": PUBMEDQA_CITATION},
    }


# ---------------- import ----------------
def _insert(rows: list[dict]) -> None:
    with session_scope() as s:
        for i in range(0, len(rows), 1000):
            s.execute(insert(EvalQuestion).on_conflict_do_nothing(index_elements=["question"]), rows[i : i + 1000])


def _count(dataset: str) -> int:
    with session_scope() as s:
        return s.scalar(select(func.count()).select_from(EvalQuestion).where(EvalQuestion.dataset == dataset))


def import_medquad(log=print, *, subsets: list[str] | None = None, answered_only: bool = False) -> dict:
    init_schema()
    path = download(MEDQUAD_ZIP, raw_dir("medquad") / "MedQuAD-master.zip", log)
    rows, per_subset, seen = [], Counter(), set()
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            parts = name.split("/")
            if not name.endswith(".xml") or len(parts) < 3:
                continue
            subset = parts[1]
            if subsets and not any(subset.startswith(x) or x in subset for x in subsets):
                continue
            for r in parse_medquad_xml(z.read(name), subset):
                if answered_only and not r["answer"]:
                    continue
                key = r["question"].lower()
                if key in seen:  # MedQuAD repeats generic questions ("What is (are) X ?") across sources
                    per_subset["duplicates_skipped"] += 1
                    continue
                seen.add(key)
                rows.append(medquad_row(r))
                per_subset[subset] += 1
    before = _count("medquad")
    _insert(rows)
    total = _count("medquad")
    with session_scope() as s:
        answered = s.scalar(select(func.count()).select_from(EvalQuestion).where(
            EvalQuestion.dataset == "medquad", EvalQuestion.gold_answer.is_not(None)))
    counts = {"questions": total, "with_gold_answer": answered, "added_this_run": total - before, **per_subset}
    record_import("medquad", name="MedQuAD (Medical Question Answering Dataset)", version="GitHub master",
                  url="https://github.com/abachaa/MedQuAD", licence=MEDQUAD_LICENCE, citation=MEDQUAD_CITATION,
                  counts={"questions": total, "with_gold_answer": answered},
                  notes="Answers absent upstream for MedlinePlus A.D.A.M., Drugs and Herbs subsets (no_gold_answer)")
    log(f"  MedQuAD: {total} questions ({answered} with a reference answer), +{total - before} this run")
    return counts


def import_pubmedqa(log=print) -> dict:
    init_schema()
    path = download(PUBMEDQA_URL, raw_dir("pubmedqa") / "ori_pqal.json", log)
    recs = parse_pubmedqa(json.loads(path.read_text(encoding="utf-8")))
    with session_scope() as s:
        have = set(s.scalars(select(EvidenceItem.evidence_id).where(
            EvidenceItem.evidence_id.in_([f"PM-{r['pmid']}" for r in recs]))))
    before = _count("pubmedqa")
    _insert([pubmedqa_row(r, f"PM-{r['pmid']}" in have) for r in recs])
    # questions imported earlier gain their gold evidence id once the abstract is in the corpus
    with session_scope() as s:
        for q in s.scalars(select(EvalQuestion).where(EvalQuestion.dataset == "pubmedqa", EvalQuestion.gold_evidence_ids == [])):
            ev = f"PM-{q.source_ref.get('pmid')}"
            if ev in have:
                q.gold_evidence_ids = [ev]
    total = _count("pubmedqa")
    decisions = Counter(r["decision"] for r in recs)
    record_import("pubmedqa-pqa-l", name="PubMedQA PQA-L (expert-labelled)", version="ori_pqal.json",
                  url="https://github.com/pubmedqa/pubmedqa", licence=PUBMEDQA_LICENCE, citation=PUBMEDQA_CITATION,
                  counts={"questions": total, "linked_to_corpus": len(have), **decisions})
    log(f"  PubMedQA: {total} questions ({dict(decisions)}), {len(have)} linked to PM- evidence in the corpus")
    return {"questions": total, "added_this_run": total - before, "linked_to_corpus": len(have), **decisions}
