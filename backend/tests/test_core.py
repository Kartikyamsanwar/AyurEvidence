"""Unit tests for logic that does not need the databases. Run: python -m pytest -q"""

from types import SimpleNamespace

from app.agents.intent import classify
from app.agents.pipeline import _route_intent
from app.agents.synthesis import offline_synthesis
from app.agents.verifier import needs_retry, precheck
from app.evaluation.metrics import _prf
from app.ingest.chunking import chunk_text, truncate_words
from app.services.pubmed import classify as classify_pt


def m(t):
    return SimpleNamespace(entity_type=t)


def test_chunking_respects_target_and_overlap():
    text = " ".join(f"Sentence number {i} talks about Withania somnifera and stress." for i in range(60))
    chunks = chunk_text(text, target_words=50)
    assert len(chunks) > 5
    assert all(len(c.split()) <= 60 for c in chunks)
    assert chunks[1].startswith(chunks[0].split(". ")[-1])  # one-sentence overlap


def test_truncate_words():
    assert truncate_words("a b c d", 2) == "a b …"
    assert truncate_words("a b", 5) == "a b"


def test_pubmed_publication_type_mapping():
    assert classify_pt(["Journal Article", "Meta-Analysis"]) == ("review_evidence", "meta_analysis")
    assert classify_pt(["Randomized Controlled Trial"]) == ("modern_clinical_evidence", "rct")
    assert classify_pt(["Case Reports"]) == ("pharmacovigilance", "case_report")
    assert classify_pt(["Review"]) == ("review_evidence", "narrative_review")


def test_intent_rules():
    assert classify("Is ashwagandha safe with thyroxine?", [m("plant")]) == "safety"
    assert classify("Ashwagandha versus sertraline for anxiety", [m("plant"), m("drug")]) == "comparative"
    assert classify("Which features are associated with Pitta dosha?", []) == "analysis"
    assert classify("Tell me about Brahmi", [m("plant")]) == "general"


def test_pipeline_routes_analysis_separately_from_evidence_queries():
    assert _route_intent({"intent": "analysis"}) == ["data_analysis"]
    assert _route_intent({"intent": "symptom"}) == ["ayurveda_evidence", "modern_evidence"]


def test_verifier_prechecks():
    bundle = {"PM-1": {"evidence_type": "rct"}}
    assert precheck({"text": "x", "evidence_ids": []}, bundle)["failure_type"] == "no_citation"
    assert precheck({"text": "x", "evidence_ids": ["PM-999"]}, bundle)["failure_type"] == "fabricated_id"
    assert precheck({"text": "x", "evidence_ids": ["PM-1"]}, bundle) is None
    assert needs_retry({"verdict": "UNSUPPORTED"})
    assert needs_retry({"verdict": "PARTIAL", "failure_type": "label_mismatch"})
    assert not needs_retry({"verdict": "PARTIAL", "failure_type": "overclaim"})


def test_prf():
    assert _prf({"a", "b"}, {"b", "c"}) == (0.5, 0.5, 0.5)
    assert _prf(set(), {"a"}) == (0.0, 0.0, 0.0)
    assert _prf({"a"}, set()) == (None, None, None)


def test_offline_synthesis_cites_every_claim_and_keeps_traditional_hedge():
    bundle = [
        {"evidence_id": "AYU-X-1", "treatment": "Ashwagandha", "system": "ayurveda", "evidence_type": "traditional_claim",
         "evidence_level": "pharmacopoeia", "intended_use": "Insomnia", "benefit": "Traditionally described for Insomnia.", "text": "t"},
        {"evidence_id": "PM-1", "treatment": "Ashwagandha", "system": "ayurveda", "evidence_type": "modern_clinical_evidence",
         "evidence_level": "rct", "benefit": "Ashwagandha improved sleep quality in adults. Further trials needed.", "text": "t"},
        {"evidence_id": "PV-1", "treatment": "Ashwagandha", "system": "ayurveda", "evidence_type": "pharmacovigilance",
         "evidence_level": "spontaneous_reports", "adverse_effect": "Nausea, Headache", "safety_flag": True, "text": "t"},
    ]
    out = offline_synthesis("q", bundle)
    assert len(out["claims"]) == 3
    assert all(c["evidence_ids"] for c in out["claims"])
    trad = next(c for c in out["claims"] if c["label"] == "traditional_claim")
    assert "not clinical proof" in trad["text"]
    assert any(c["section"] == "safety" for c in out["claims"])


def test_sentence_split_keeps_species_abbreviations():
    from app.ingest.chunking import split_sentences

    s = split_sentences("While W. somnifera reduced stress, effects were small. More trials are needed.")
    assert s == ["While W. somnifera reduced stress, effects were small.", "More trials are needed."]


def test_benefit_sentence_prefers_treatment_specific_statement():
    from app.ingest.seed import benefit_sentence

    rec = {"abstract_sections": [
        {"label": "RESULTS", "text": "Ashwagandha lowered cortisol versus placebo. Sertraline data were heterogeneous."},
        {"label": "CONCLUSIONS", "text": "Antidepressants show efficacy in GAD. Withania somnifera may reduce anxiety."},
    ]}
    assert benefit_sentence(rec, ["Ashwagandha", "Withania somnifera"]) == "Withania somnifera may reduce anxiety."
    assert benefit_sentence(rec, []) == "Antidepressants show efficacy in GAD. Withania somnifera may reduce anxiety."


def test_symptom_intent_and_emergency_flags():
    from app.agents.intent import emergency_flags

    assert classify("I have a fever, what should I do?", [m("condition")]) == "symptom"
    assert classify("bukhar hai", [m("condition")]) == "symptom"
    assert classify("my head is pounding since 2 days", []) == "symptom"
    assert classify("Ayurveda vs modern for fever", [m("condition")]) == "comparative"
    assert emergency_flags("I have chest pain and fever") == ["chest pain"]
    assert emergency_flags("I have a mild cold") == []


def test_medlineplus_sentence_extraction():
    from app.services.medlineplus import advice_sentences, red_flag_sentences

    text = ("A fever is a body temperature that is higher than normal. It is also important to drink enough liquids, "
            "to prevent dehydration. Call your health care provider if the fever lasts more than three days.")
    assert advice_sentences(text) == ["It is also important to drink enough liquids, to prevent dehydration."]
    assert red_flag_sentences(text) == ["Call your health care provider if the fever lasts more than three days."]


def test_safety_scope_excludes_unrelated_bundle_treatments():
    from app.agents.evidence import safety_scope

    bundle = [{"treatment_entity_id": 1, "condition_entity_id": 50},   # Shatavari, lactation
              {"treatment_entity_id": 9, "condition_entity_id": None},  # atorvastatin label retrieved by similarity
              {"treatment_entity_id": 7, "condition_entity_id": 60}]    # lactulose, constipation
    safety_q = {"intent": "safety", "treatment_ids": [1], "comparator_drug_ids": [], "condition_ids": []}
    assert safety_scope(safety_q, bundle) == {1}
    comparative = {"intent": "comparative", "treatment_ids": [1], "comparator_drug_ids": [4], "condition_ids": [50]}
    assert safety_scope(comparative, bundle) == {1, 4}
    symptom = {"intent": "symptom", "treatment_ids": [], "comparator_drug_ids": [7], "condition_ids": [60]}
    assert safety_scope(symptom, bundle) == {7}  # options for the asked condition only, not the atorvastatin item
    symptom2 = {**symptom, "condition_ids": [50, 60]}
    assert safety_scope(symptom2, bundle) == {1, 7}


def test_traditional_claims_for_other_conditions_are_dropped():
    from app.agents.evidence import off_condition_claim

    headache = {11}
    assert off_condition_claim({"evidence_type": "traditional_claim", "condition_entity_id": 22}, headache)  # osteoarthritis
    assert not off_condition_claim({"evidence_type": "traditional_claim", "condition_entity_id": 11}, headache)
    assert not off_condition_claim({"evidence_type": "traditional_claim", "condition_entity_id": None}, headache)
    assert not off_condition_claim({"evidence_type": "rct", "condition_entity_id": 22}, headache)  # studies are reranked, not filtered
    assert not off_condition_claim({"evidence_type": "traditional_claim", "condition_entity_id": 22}, set())  # no condition asked


def test_study_excerpt_keeps_title_and_findings_not_background():
    from app.agents.evidence import study_excerpt

    title = "Ashwagandha in subclinical hypothyroidism: a randomized trial"
    text = (f"{title}. BACKGROUND: Thyroid disorders are common. " + "Background words. " * 60 +
            "METHODS: Fifty subjects were randomized. RESULTS: Ashwagandha improved serum TSH (p < 0.001). "
            "CONCLUSION: Treatment may normalise thyroid indices.")
    out = study_excerpt(text, title)
    assert out.startswith(title + ". RESULTS:")
    assert "improved serum TSH (p < 0.001)" in out and out.endswith("normalise thyroid indices.")
    assert "Background words" not in out
    # long findings: the conclusion survives, the front of the results is dropped
    long = f"{title}. RESULTS: " + "data " * 300 + "CONCLUSIONS: It works."
    out = study_excerpt(long, title, max_words=50)
    assert out.endswith("CONCLUSIONS: It works.") and "… " in out and len(out.split()) <= 50 + 12
    # unlabelled abstract: title + its end
    plain = f"{title}. " + "intro " * 300 + "Overall the extract was safe."
    assert study_excerpt(plain, title, max_words=20).endswith("Overall the extract was safe.")
