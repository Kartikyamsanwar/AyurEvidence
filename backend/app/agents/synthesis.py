"""Synthesis agent (no tools): evidence bundle -> structured comparative report, evidence_id per claim."""

import re
import time

from app.ingest.chunking import split_sentences
from app.services import llm

SYSTEM = """You are the Synthesis Agent of an evidence-grounded research prototype that compares Ayurveda and modern medicine.
You are NOT a clinician and must not give diagnosis, dosing or prescribing advice.

Write a structured comparative report using ONLY the evidence bundle provided.
Return JSON: {"summary": "<2-3 neutral sentences>", "claims": [{"section": "guidance|ayurveda|modern|safety|comparison",
"text": "<one factual sentence>", "label": "<evidence_type>", "evidence_ids": ["<id>", ...]}]}

Rules:
1. Every claim cites at least one evidence_id that appears in the bundle. Never invent ids.
2. "label" must equal the evidence_type of the cited evidence (traditional_claim, modern_clinical_evidence,
   review_evidence, regulatory_label, pharmacovigilance, clinical_guidance).
3. Traditional claims must be phrased as what classical Ayurvedic sources describe — never as proven efficacy.
4. State only what the cited text actually says; keep the study's own hedging (e.g. "may", "small trial").
5. If the bundle contains safety / pharmacovigilance evidence, include at least one safety claim.
6. Keep both systems in their own vocabulary; compare evidence strength neutrally (traditional vs RCT vs review).
7. Produce 4 to 9 claims, each a single sentence.
8. If the user describes a symptom ("I have …, what should I do?"): start with "guidance" claims taken from
   clinical_guidance evidence (general self-care and when to see a doctor), then Ayurvedic options (say clearly
   whether each is a traditional claim or has clinical trial evidence), then modern options, then safety.
   Never give doses or tell the user to take a specific product; present options and their evidence."""


def _bundle_text(bundle: list[dict]) -> str:
    lines = []
    for e in bundle:
        meta = f"type={e['evidence_type']} level={e['evidence_level']} system={e['system']} treatment={e['treatment']}"
        if e.get("intended_use"):
            meta += f" use={e['intended_use']}"
        if e.get("safety_flag"):
            meta += " SAFETY"
        lines.append(f"[{e['evidence_id']}] {meta}\n{e['text']}")
    return "\n\n".join(lines)


def _retry_text(failing: list[dict]) -> str:
    if not failing:
        return ""
    rows = "\n".join(f"- \"{f['text']}\" cited {f['cited_evidence_ids']}: {f['verdict']} ({f.get('failure_type')}) — {f.get('rationale', '')}"
                     for f in failing)
    return ("\n\nYour previous draft FAILED independent verification for these claims:\n" + rows +
            "\nRewrite the report: re-cite the evidence that actually supports each statement, weaken it to match the "
            "evidence, or drop it. Keep the claims that passed.")


def llm_synthesis(query: str, bundle: list[dict], failing: list[dict] | None = None) -> tuple[dict, llm.LLMResult]:
    user = f"Question: {query}\n\nEvidence bundle:\n{_bundle_text(bundle)}{_retry_text(failing or [])}"
    data, res = llm.complete_json(SYSTEM, user, max_tokens=3000)  # includes the model's (low-effort) reasoning tokens
    claims = []
    for c in data.get("claims", []):
        ids = c.get("evidence_ids") or c.get("evidence_id") or []
        if isinstance(ids, str):
            ids = [ids]
        claims.append({"section": c.get("section", "comparison"), "text": str(c.get("text", "")).strip(),
                       "label": c.get("label"), "evidence_ids": [str(i).strip("[] ") for i in ids]})
    return {"summary": data.get("summary", ""), "claims": [c for c in claims if c["text"]]}, res


# ----------------- offline (extractive) synthesizer -----------------
LEVEL_PHRASE = {
    "meta_analysis": "A meta-analysis", "systematic_review": "A systematic review", "rct": "A randomized controlled trial",
    "clinical_study": "A clinical study", "observational": "An observational study", "narrative_review": "A review",
    "case_report": "A case report", "spontaneous_reports": "Spontaneous adverse-event reports",
    "preclinical": "A preclinical (animal or laboratory) study", "unclassified": "A non-clinical publication",
}


def _first_sentence(text: str, max_words: int = 45) -> str:
    sents = split_sentences((text or "").strip())
    s = sents[0] if sents else ""
    words = s.split()
    if len(words) <= max_words:
        return s if s.endswith((".", "!", "?")) else s + "."
    return " ".join(words[:max_words]).rstrip(",;:") + " …"


def _source_ref(e: dict) -> str:
    title = (e.get("source") or {}).get("title") or ""
    words = title.split()
    short = " ".join(words[:12]) + (" …" if len(words) > 12 else "")
    return f"“{short.rstrip('.')}”" if short else ""


def offline_synthesis(query: str, bundle: list[dict], failing: list[dict] | None = None) -> dict:
    drop = {(f["text"]) for f in (failing or [])}
    claims = []
    per_section: dict[str, int] = {}

    def add(section, text, label, ids, cap):
        if text in drop or per_section.get(section, 0) >= cap:
            return
        per_section[section] = per_section.get(section, 0) + 1
        claims.append({"section": section, "text": text, "label": label, "evidence_ids": ids})

    for e in bundle:
        t, et = e["treatment"], e["evidence_type"]
        if et == "clinical_guidance":
            for sent in split_sentences(e.get("benefit") or "")[:3]:
                add("guidance", f"MedlinePlus (U.S. National Library of Medicine) guidance on {(e.get('intended_use') or 'this condition').lower()}: {sent}",
                    et, [e["evidence_id"]], 3)
            continue
        if e.get("safety_flag") and (e.get("adverse_effect") or e.get("interaction") or e.get("contraindication")):
            if e.get("interaction") and et != "regulatory_label":
                add("safety", f"Reported interaction: {_first_sentence(e['interaction'], 40)}", et, [e["evidence_id"]], 4)
            elif e["evidence_level"] == "spontaneous_reports":
                add("safety", f"Spontaneous adverse-event reports for {t} most often list {e['adverse_effect']}; such counts do not establish causation.",
                    et, [e["evidence_id"]], 4)
            elif et == "regulatory_label" and e["evidence_id"].startswith("SIDER-"):
                # SIDER pools every label of the compound (all formulations and populations), so it is not "the" label
                add("safety", f"SIDER, which extracts side effects from {t} drug labels (all formulations), lists: "
                              f"{e['adverse_effect']}.", et, [e["evidence_id"]], 4)
            elif et == "regulatory_label":
                field = e.get("contraindication") or e.get("adverse_effect") or e.get("interaction")
                add("safety", f"The FDA label for {t} states: {_first_sentence(field, 35)}", et, [e["evidence_id"]], 4)
            else:
                add("safety", f"{LEVEL_PHRASE.get(e['evidence_level'], 'A publication')} ({_source_ref(e)}) examines "
                    f"{e['adverse_effect'].lower()} in relation to {t}.", et, [e["evidence_id"]], 4)
            continue
        section = "ayurveda" if e["system"] == "ayurveda" else "modern"
        if et == "traditional_claim":
            add(section, f"Classical Ayurvedic sources describe {t} for {(e.get('intended_use') or 'general use').lower()} "
                f"— a traditional claim, not clinical proof.", et, [e["evidence_id"]], 4)
        elif et == "regulatory_label" and e.get("benefit"):
            add(section, f"The FDA label for {t} lists its indication as: {_first_sentence(e['benefit'], 35)}", et, [e["evidence_id"]], 4)
        elif e.get("benefit"):
            add(section, f"{LEVEL_PHRASE.get(e['evidence_level'], 'A study')} ({_source_ref(e)}) reported: {_first_sentence(e['benefit'])}",
                et, [e["evidence_id"]], 4)

    ay = [e for e in bundle if e["system"] == "ayurveda" and not e.get("safety_flag")]
    mo = [e for e in bundle if e["system"] == "modern" and not e.get("safety_flag") and e["evidence_type"] != "clinical_guidance"]

    def profile(items):
        trad = sum(e["evidence_type"] == "traditional_claim" for e in items)
        clin = sum(e["evidence_type"] in ("modern_clinical_evidence", "review_evidence") for e in items)
        lab = sum(e["evidence_type"] == "regulatory_label" for e in items)
        return trad, clin, lab

    at, ac, _ = profile(ay)
    _, mc, ml = profile(mo)
    summary = (f"Retrieved {len(ay)} Ayurveda-side items ({at} traditional claims, {ac} clinical/review studies) and "
               f"{len(mo)} modern-medicine items ({mc} clinical/review studies, {ml} FDA label sections). "
               "Traditional claims and clinical trial evidence are different evidence types and are reported separately. "
               "Generated offline (extractive) — set LLM_PROVIDER for abstractive synthesis.")
    return {"summary": summary, "claims": claims}


def synthesis_node(state) -> dict:
    t0 = time.perf_counter()
    attempt = state.get("attempt", 0) + 1
    failing = state.get("failing") if attempt > 1 else None
    bundle = state.get("bundle", [])
    pt = ct = 0
    mode = "offline-extractive"
    if llm.available():
        try:
            draft, res = llm_synthesis(state["query"], bundle, failing)
            pt, ct, mode = res.prompt_tokens, res.completion_tokens, f"llm:{llm.model_name()}"
        except Exception as e:
            draft = offline_synthesis(state["query"], bundle, failing)
            mode = f"offline-extractive (LLM error: {type(e).__name__})"
    else:
        draft = offline_synthesis(state["query"], bundle, failing)
    history = list(state.get("history", []))
    if attempt > 1 and state.get("draft"):
        history.append({"attempt": attempt - 1, "draft": state["draft"], "verdicts": state.get("verdicts", [])})
    return {
        "draft": draft, "attempt": attempt, "history": history,
        "prompt_tokens": pt, "completion_tokens": ct,
        "trace": [{"agent": "Synthesis", "summary": f"attempt {attempt}: {len(draft['claims'])} claims ({mode})",
                   "output": {"attempt": attempt, "mode": mode, "claims": draft["claims"]},
                   "latency_ms": int((time.perf_counter() - t0) * 1000), "tokens": pt + ct}],
    }
