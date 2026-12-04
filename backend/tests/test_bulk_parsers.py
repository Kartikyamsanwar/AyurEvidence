"""Parser tests for the bulk importers (no network, no databases). Fixtures mirror the real file layouts."""

import io
import json
from types import SimpleNamespace

from app.ingest import evalsets, imppat, sider
from app.ingest.datasets import read_tsv_text
from app.ingest.pubmed_bulk import herb_query, is_excluded, pick_mentions
from app.services import pubmed


def tsv(text: str, **kw):
    return list(read_tsv_text(io.StringIO(text.lstrip("\n")), **kw))


# ---------------- PubMed ----------------
EFETCH = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle>
  <MedlineCitation><PMID>111</PMID>
   <Article>
    <Journal><Title>J Ethnopharmacol</Title><JournalIssue><PubDate><MedlineDate>2019 Jan-Feb</MedlineDate></PubDate></JournalIssue></Journal>
    <ArticleTitle>Ashwagandha for <i>stress</i>: an RCT</ArticleTitle>
    <Abstract>
     <AbstractText Label="RESULTS">Cortisol fell.</AbstractText>
     <AbstractText Label="CONCLUSIONS">Ashwagandha reduced stress.</AbstractText>
    </Abstract>
    <AuthorList><Author><LastName>Rao</LastName><Initials>K</Initials></Author><Author><LastName>Iyer</LastName></Author></AuthorList>
    <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
   </Article>
   <ChemicalList><Chemical><NameOfSubstance>Plant Extracts</NameOfSubstance></Chemical></ChemicalList>
   <MeshHeadingList><MeshHeading><DescriptorName>Humans</DescriptorName></MeshHeading></MeshHeadingList>
  </MedlineCitation>
  <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1/x</ArticleId></ArticleIdList></PubmedData>
 </PubmedArticle>
 <PubmedArticle>
  <MedlineCitation><PMID>222</PMID><Article><Journal><Title>X</Title></Journal><ArticleTitle>No abstract</ArticleTitle></Article></MedlineCitation>
 </PubmedArticle>
</PubmedArticleSet>"""


def test_parse_efetch_extracts_fields_and_skips_missing_abstracts():
    recs = pubmed.parse_efetch(EFETCH)
    assert len(recs) == 1
    r = recs[0]
    assert r["pmid"] == "111" and r["year"] == 2019 and r["doi"] == "10.1/x"
    assert r["title"] == "Ashwagandha for stress: an RCT"
    assert [s["label"] for s in r["abstract_sections"]] == ["RESULTS", "CONCLUSIONS"]
    assert r["authors"] == ["Rao K", "Iyer"]
    assert r["mesh"] == ["Humans"] and r["chemicals"] == ["Plant Extracts"]


def test_classify_uses_mesh_for_preclinical_only_when_given():
    assert pubmed.classify(["Journal Article"], ["Animals", "Rats"]) == ("modern_clinical_evidence", "preclinical")
    # MeSH Humans alone (no intervention cue) is not enough to call an article clinical
    assert pubmed.classify(["Journal Article"], ["Animals", "Humans"]) == ("modern_clinical_evidence", "unclassified")
    t = "Ashwagandha in stressed adults: a randomized, placebo-controlled study"
    assert pubmed.classify(["Journal Article"], [], t, title=t) == ("modern_clinical_evidence", "rct")
    assert pubmed.classify(["Journal Article"]) == ("modern_clinical_evidence", "clinical_study")
    assert pubmed.classify(["Randomized Controlled Trial"], ["Animals"]) == ("modern_clinical_evidence", "rct")


def test_search_all_splits_by_year_above_esearch_ceiling(monkeypatch):
    calls = []

    def fake_get(path, params, post=False):
        lo, hi = int(params["mindate"]), int(params["maxdate"])
        calls.append((lo, hi))
        n = 15000 if hi - lo > 10 else 10  # wide ranges exceed the 10k ceiling
        ids = [f"{hi}{i}" for i in range(min(n, 3))]
        return SimpleNamespace(json=lambda: {"esearchresult": {"count": str(n), "idlist": ids}})

    monkeypatch.setattr(pubmed, "_get", fake_get)
    ids = pubmed.search_all("curcumin", min_year=2000, max_year=2023)
    assert calls[0] == (2000, 2023)
    leaves = [(lo, hi) for lo, hi in calls if hi - lo <= 10]  # ranges small enough to be fetched
    assert sum(hi - lo + 1 for lo, hi in leaves) == 24  # together they cover 2000-2023 exactly once
    assert ids[0].startswith("2023")  # newest range first
    assert len(ids) == len(set(ids))
    assert pubmed.search_all("curcumin", min_year=2000, max_year=2023, limit=4) == ids[:4]


def test_herb_query_drops_short_and_ambiguous_terms():
    q = herb_query(["Guduchi", "Tinospora cordifolia", "Giloy", "Amrita", "bel"])
    assert q == '("Guduchi"[tiab] OR "Tinospora cordifolia"[tiab] OR "Giloy"[tiab])'


def test_excluded_publication_types_and_mention_preference():
    assert is_excluded({"publication_types": ["Journal Article", "Retracted Publication"]})
    assert not is_excluded({"publication_types": ["Randomized Controlled Trial"]})
    m = lambda t, n: SimpleNamespace(entity_type=t, canonical_name=n)  # noqa: E731
    assert pick_mentions([m("condition", "Fever")], [m("plant", "Tulsi")], {"plant"}).canonical_name == "Tulsi"
    assert pick_mentions([m("plant", "Guduchi")], [m("plant", "Tulsi")], {"plant"}).canonical_name == "Guduchi"
    assert pick_mentions([], [], {"plant"}) is None


# ---------------- IMPPAT ----------------
PLANTS = """
Plant_identifier\tIndian_Medicinal_plant\tSynonymous names\tKingdom\tFamily\tGroup\tCommon_name\tIUCN_Red_List_Category\tSystem_of_Medicine
IMPPAT3_PLTID003254\tWithania somnifera\tWithania somnifera|Physalis somnifera|Withania sominifera\tPlantae\tSolanaceae\tAngiosperms\tAshwagandha\t\tAyurveda,Siddha,Unani
IMPPAT3_PLTID000003\tAbelmoschus manihot\tHibiscus manihot|Abelmoschus manihot\tPlantae\tMalvaceae\tAngiosperms\tSweet Hibiscus\t\t
"""


def test_parse_imppat_plants():
    p = imppat.parse_plants(tsv(PLANTS))
    assert p[0]["name"] == "Withania somnifera"
    assert p[0]["synonyms"] == ["Physalis somnifera", "Withania sominifera"]  # own name removed
    assert p[0]["systems"] == ["Ayurveda", "Siddha", "Unani"]
    assert p[1]["systems"] == [] and p[1]["iucn"] is None and p[1]["common_name"] == "Sweet Hibiscus"


def test_parse_imppat_associations_merge_parts_and_drop_blanks():
    pc = imppat.parse_plant_chemicals(tsv("""
Plant_identifier\tIndian_Medicinal_plant\tPlant_part\tIMPPAT_Phytochemical_identifier\tReference_identifier
P1\tA b\tseed\tC1\tCID_1
P1\tA b\tflower\tC1\tCID_1
P1\tA b\t\tC2\tCID_2
P2\tC d\tleaf\t\tCID_3
"""))
    assert pc == {("P1", "C1"): ["flower", "seed"], ("P1", "C2"): []}
    pu = imppat.parse_plant_uses(tsv("""
IMPPAT_Plant_identifier\tIndian_Medicinal_plant\tPlant_part\tIMPPAT_Therapeutic_use_identifier\tTherapeutic_use
P1\tA b\t\tT1\tfever
P1\tA b\troot\tT1\tfever
P1\tA b\t\tT2\t
"""))
    assert pu == {("P1", "fever"): ["root"]}
    chems = imppat.parse_chemicals(tsv("""
IMPPAT_Phytochemical_identifier\tReference_identifier\tPhytochemical name_standardised\tSynonymous chemical names\tPubchem_CID\tInChIKey
C1\tCID_5793\tD-Glucose\tglucose\tCID_5793\tWQZ
C2\tX\t\t\t\t
"""))
    assert chems == {"C1": {"imppat_id": "C1", "name": "D-Glucose", "pubchem_cid": "5793", "inchikey": "WQZ"}}
    assert imppat.display_name("skin diseases") == "Skin diseases"


# ---------------- SIDER ----------------
SE = "\n".join([
    "CID100004091\tCID000004091\tC0000729\tLLT\tC0000729\tAbdominal cramps",
    "CID100004091\tCID000004091\tC0000729\tPT\tC0000737\tAbdominal pain",
    "CID100004091\tCID000004091\tC0022660\tPT\tC0022660\tLactic acidosis",
    "CID100009999\tCID000009999\tC0027497\tPT\tC0027497\tNausea",
])
FREQ = "\n".join([
    "CID100004091\tCID000004091\tC0000737\t\t21%\t0.21\t0.21\tPT\tC0000737\tAbdominal pain",
    "CID100004091\tCID000004091\tC0000737\t\tcommon\t0.01\t0.1\tPT\tC0000737\tAbdominal pain",
    "CID100004091\tCID000004091\tC0000737\tplacebo\t40%\t0.4\t0.4\tPT\tC0000737\tAbdominal pain",
    "CID100004091\tCID000004091\tC0022660\t\trare\t0.0001\tn/a\tPT\tC0022660\tLactic acidosis",
])


def test_parse_sider_side_effects_and_frequencies():
    names = sider.parse_drug_names(tsv("CID100004091\tmetformin\nCID100002713\tchlorhexidine\nCID100029089\tchlorhexidine",
                                       header=False, fieldnames=["cid", "name"]))
    assert names["chlorhexidine"] == {"CID100002713", "CID100029089"}
    se = sider.parse_side_effects(tsv(SE, header=False, fieldnames=sider.SE_COLS), {"CID100004091"})
    assert set(se["CID100004091"]) == {"C0000737", "C0022660"}  # LLT dropped, other drug dropped
    fr = sider.parse_frequencies(tsv(FREQ, header=False, fieldnames=sider.FREQ_COLS), {"CID100004091"})
    assert fr[("CID100004091", "C0000737")] == {"labels": ["21%", "common"], "upper": 0.21}  # placebo arm ignored
    assert fr[("CID100004091", "C0022660")] == {"labels": ["rare"], "upper": None}
    assert sider.sider_page("CID100004091") == "http://sideeffects.embl.de/drugs/4091/"
    text = sider.describe("Metformin", [{"name": "Abdominal pain", "labels": ["21%"], "upper": 0.21},
                                        {"name": "Lactic acidosis", "labels": ["rare"], "upper": None}])
    assert "Abdominal pain (21%)" in text and "Without a stated frequency: Lactic acidosis" in text


# ---------------- MedQuAD / PubMedQA ----------------
MEDQUAD = """<?xml version="1.0" encoding="UTF-8"?>
<Document id="0000001" source="NIDDK" url="http://www.niddk.nih.gov/acromegaly">
<Focus>Acromegaly</Focus>
<FocusAnnotations><UMLS><CUIs><CUI>C0001206</CUI></CUIs><SemanticGroup>Disorders</SemanticGroup></UMLS></FocusAnnotations>
<QAPairs>
 <QAPair pid="1"><Question qid="0000001-1" qtype="information">What is (are) Acromegaly ?</Question>
  <Answer>Acromegaly is a hormonal disorder.  It results from excess GH.</Answer></QAPair>
 <QAPair pid="2"><Question qid="0000001-2" qtype="side effects">What are the side effects of X ?</Question><Answer></Answer></QAPair>
</QAPairs>
</Document>"""


def test_parse_medquad_and_row_mapping():
    recs = evalsets.parse_medquad_xml(MEDQUAD, "5_NIDDK_QA")
    assert len(recs) == 2 and recs[0]["answer"] == "Acromegaly is a hormonal disorder. It results from excess GH."
    assert recs[1]["answer"] is None and recs[0]["cuis"] == ["C0001206"]
    row = evalsets.medquad_row(recs[0])
    assert row["dataset"] == "medquad" and row["annotation_status"] == "dataset_gold"
    assert row["condition_terms"] == ["Acromegaly"] and row["treatment_terms"] == []
    assert row["gold_facts"] == ["Acromegaly is a hormonal disorder.", "It results from excess GH."]
    assert row["source_ref"]["url"] == "http://www.niddk.nih.gov/acromegaly" and "CC BY" in row["source_ref"]["licence"]
    no_ans = evalsets.medquad_row(recs[1])
    assert no_ans["annotation_status"] == "no_gold_answer" and no_ans["query_type"] == "safety"


def test_parse_pubmedqa_and_row_mapping():
    data = json.loads(json.dumps({"21645374": {
        "QUESTION": "Do mitochondria  play a role?", "CONTEXTS": ["a", "b"], "LABELS": ["BACKGROUND", "RESULTS"],
        "MESHES": ["Apoptosis"], "YEAR": "2011", "final_decision": "yes", "LONG_ANSWER": "Results depicted dynamics."}}))
    recs = evalsets.parse_pubmedqa(data)
    assert recs[0]["question"] == "Do mitochondria play a role?" and recs[0]["pmid"] == "21645374"
    row = evalsets.pubmedqa_row(recs[0], have_evidence=True)
    assert row["gold_evidence_ids"] == ["PM-21645374"] and row["gold_answer"].startswith("yes.")
    assert row["source_ref"]["contexts"] == ["a", "b"]
    assert evalsets.pubmedqa_row(recs[0], have_evidence=False)["gold_evidence_ids"] == []


# ---------------- study design + literature-mode terminology ----------------
def test_study_design_never_calls_lab_or_unindexed_work_clinical():
    sd = pubmed.study_design
    assert sd([], "Bacopa monnieri extract ameliorated hypothyroidism in female Swiss mice.") == "preclinical"
    assert sd([], "Particle size reduction of red ginger powder: extraction yield and HPLC profile.") == "preclinical"
    assert sd([], "Sixty patients were enrolled and received ashwagandha or placebo.") == "clinical_study"
    assert sd([], "A historical note on the Charaka Samhita.") == "unclassified"
    assert sd(["Animals", "Rats"], "") == "preclinical"
    assert sd(["Humans", "Cell Line, Tumor"], "") == "preclinical"  # human cell lines are not human subjects
    # "patients" alone is not a clinical study: lab papers test isolates from patients
    assert sd([], "Antimicrobial evaluation of plants against Salmonella isolates from patients.") == "preclinical"
    assert sd([], "An ethnobotanical survey: 120 informants were interviewed.") == "observational"
    assert sd([], "Twelve women received the extract.", title="In silico docking of withanolides") == "preclinical"
    assert pubmed.classify(["Journal Article"], None, "Mice were fed curcumin.") == ("modern_clinical_evidence", "preclinical")
    t = "Herbal medicine in Cameroon: a systematic review and meta-analysis"
    assert pubmed.classify(["Journal Article"], None, t, title=t) == ("review_evidence", "meta_analysis")
    assert pubmed.review_level("Neem in oral health: a narrative review") == "narrative_review"
    assert pubmed.review_level("Reviewing outcomes of ginger use") is None


def _toy_terminology():
    from app.services.terminology import Terminology

    t = Terminology()
    ents = {1: ("condition", "Stress and anxiety", ["stress", "anxiety"]), 2: ("plant", "Haridra", ["curcumin"]),
            3: ("phytochemical", "Curcumin", ["curcumin"]), 4: ("condition", "Fever", ["temperature", "fever"])}
    for eid, (etype, name, syns) in ents.items():
        t.entities[eid] = SimpleNamespace(entity_type=etype, canonical_name=name, system=None)
        t.matcher.add(str(eid), [t.nlp.make_doc(x) for x in [name, *syns]])
    t.loaded = True
    return t


def test_literature_mode_masks_false_friends_and_lay_terms():
    t = _toy_terminology()
    text = "Curcumin reduced oxidative stress at room temperature."
    assert {m.canonical_name for m in t.extract(text)} == {"Haridra", "Curcumin", "Stress and anxiety", "Fever"}
    assert {m.canonical_name for m in t.extract(text, literature=True)} == {"Haridra", "Curcumin"}
    # a real condition later in the text still counts once the lay mention is dropped
    hits = t.extract("Stress markers fell; anxiety scores and fever improved.", literature=True)
    assert [m.canonical_name for m in hits] == ["Stress and anxiety", "Fever"] and hits[0].text == "anxiety"
