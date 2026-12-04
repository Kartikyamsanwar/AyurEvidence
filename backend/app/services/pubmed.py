"""PubMed via NCBI E-utilities (free, public). https://www.ncbi.nlm.nih.gov/books/NBK25501/"""

import re
import time
import xml.etree.ElementTree as ET

import httpx

from app.config import get_settings

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
_last_call = 0.0


def _params(extra: dict) -> dict:
    s = get_settings()
    p = {"db": "pubmed", "tool": "ayurevidence", **extra}
    if s.ncbi_email:
        p["email"] = s.ncbi_email
    if s.ncbi_api_key:
        p["api_key"] = s.ncbi_api_key
    return p


def _get(path: str, params: dict, *, post: bool = False) -> httpx.Response:
    # NCBI allows 3 req/s without a key, 10 with one
    global _last_call
    gap = 0.12 if get_settings().ncbi_api_key else 0.4
    for attempt in range(5):
        wait = gap - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        try:
            if post:  # long id lists go in the body (NCBI recommends POST beyond ~200 ids)
                r = httpx.post(f"{EUTILS}/{path}", data=_params(params), timeout=90)
            else:
                r = httpx.get(f"{EUTILS}/{path}", params=_params(params), timeout=60)
        except httpx.TransportError:
            _last_call = time.monotonic()
            time.sleep(2 * (attempt + 1))
            continue
        _last_call = time.monotonic()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        return r
    raise RuntimeError(f"NCBI {path} failed after retries")


def search(term: str, retmax: int = 5) -> list[str]:
    r = _get("esearch.fcgi", {"term": term, "retmax": retmax, "retmode": "json", "sort": "relevance"})
    return r.json().get("esearchresult", {}).get("idlist", [])


ESEARCH_MAX = 9999  # PubMed esearch returns at most the first 10,000 ids of any query


def count(term: str) -> int:
    r = _get("esearch.fcgi", {"term": term, "retmax": 0, "retmode": "json"})
    return int(r.json()["esearchresult"]["count"])


def search_all(term: str, *, limit: int | None = None, min_year: int = 1900, max_year: int | None = None, log=None) -> list[str]:
    """All PMIDs for `term` (newest first), up to `limit`.

    Uses esearch with usehistory=y; queries above PubMed's 10k-id ceiling are split into publication-year ranges
    (recursively halved until each range fits), which is NCBI's documented workaround.
    """
    max_year = max_year or time.gmtime().tm_year + 1
    out: list[str] = []
    seen: set[str] = set()

    def run(lo: int, hi: int):
        if limit and len(out) >= limit:
            return
        params = {"term": term, "retmode": "json", "usehistory": "y", "sort": "pub_date",
                  "datetype": "pdat", "mindate": str(lo), "maxdate": str(hi), "retmax": ESEARCH_MAX}
        res = _get("esearch.fcgi", params).json()["esearchresult"]
        n = int(res["count"])
        if n > ESEARCH_MAX and hi > lo:
            mid = (lo + hi) // 2
            run(mid + 1, hi)  # newest first
            run(lo, mid)
            return
        if log:
            log(f"    esearch {lo}-{hi}: {n} ids")
        for pmid in res.get("idlist", []):
            if pmid not in seen:
                seen.add(pmid)
                out.append(pmid)

    run(min_year, max_year)
    return out[:limit] if limit else out


def fetch(pmids: list[str]) -> list[dict]:
    if not pmids:
        return []
    r = _get("efetch.fcgi", {"id": ",".join(pmids), "retmode": "xml"}, post=len(pmids) > 50)
    return parse_efetch(r.content)


def parse_efetch(xml: bytes | str) -> list[dict]:
    """PubmedArticleSet XML -> records (articles without an abstract are skipped)."""
    root = ET.fromstring(xml)
    out = []
    for art in root.findall(".//PubmedArticle"):
        med = art.find("MedlineCitation")
        a = med.find("Article")
        sections = []
        for ab in a.findall("Abstract/AbstractText"):
            text = "".join(ab.itertext()).strip()
            if text:
                sections.append({"label": (ab.get("Label") or "ABSTRACT").upper(), "text": text})
        if not sections:
            continue
        authors = []
        for au in a.findall("AuthorList/Author"):
            last, init = au.findtext("LastName"), au.findtext("Initials")
            if last:
                authors.append(f"{last} {init or ''}".strip())
        year = a.findtext("Journal/JournalIssue/PubDate/Year") or (
            (a.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        )
        doi = None
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = aid.text
        out.append(
            {
                "pmid": med.findtext("PMID"),
                "title": "".join(a.find("ArticleTitle").itertext()).strip(),
                "journal": a.findtext("Journal/Title"),
                "year": int(year) if year and year.isdigit() else None,
                "authors": authors,
                "doi": doi,
                "publication_types": [pt.text for pt in a.findall("PublicationTypeList/PublicationType") if pt.text],
                "abstract_sections": sections,
                "mesh": [d.text for d in med.findall("MeshHeadingList/MeshHeading/DescriptorName") if d.text],
                "chemicals": [c.text for c in med.findall("ChemicalList/Chemical/NameOfSubstance") if c.text],
            }
        )
    return out


_TRIAL = re.compile(
    r"\b(?:enrolled|recruited|randomi[sz]ed|randomly (?:assigned|allocated)|placebo|open[- ]label|single[- ]arm|"
    r"double[- ]blind|single[- ]blind|crossover|clinical trial|clinical study|pilot study|intervention group|"
    r"(?:patients|participants|subjects|volunteers|women|men|children|adults) (?:were|received|took|consumed|underwent)|"
    r"healthy volunteers)\b", re.I)
_OBSERVATIONAL = re.compile(
    r"\b(?:cohort|case[- ]control|cross[- ]sectional|retrospective(?:ly)?|prospective(?:ly)?|registry|questionnaires?|"
    r"surveys?|surveyed|interviews?|interviewed|informants|chart review|medical records)\b", re.I)
_PRECLINICAL = re.compile(
    r"\b(?:mice|mouse|murine|rats?|wistar|sprague[- ]dawley|rabbits?|zebrafish|drosophila|guinea pigs?|broilers?|"
    r"in vitro|in vivo|in silico|molecular docking|network pharmacology|cell lines?|cultured cells|cells were|hepg2|"
    r"mcf-7|raw ?264\.7|hela|caco-2|huvecs?|ic50|cytotoxic\w*|animal models?|nanoparticles?|antibacterial|"
    r"antimicrobial|antifungal|biofilms?|isolates|strains|hplc|lc-ms|gc-ms|phytochemical (?:analysis|screening|profil\w*)|"
    r"characteri[sz]ation|constituents|metabolomics?|transcriptom\w*|multi-omics|cell suspension|seedlings?)\b", re.I)
_REVIEW_TITLE = [(re.compile(r"meta-?analys", re.I), "meta_analysis"),
                 (re.compile(r"systematic (?:review|literature review)|scoping review|umbrella review", re.I), "systematic_review"),
                 (re.compile(r"\b(?:a |narrative |comprehensive |critical |mini-?)review\b|: review\b|\breview of\b", re.I),
                  "narrative_review")]
_CELL_MESH = {"in vitro techniques", "cell line", "cell line, tumor", "cells, cultured", "molecular docking simulation"}


def study_design(mesh: list[str] | None, text: str | None, title: str | None = None) -> str:
    """Design of an article with no trial / review publication type:
    clinical_study | observational | preclinical | unclassified.

    MEDLINE indexing (MeSH, publication types beyond "Journal Article") lags publication by months, so text cues decide
    for the newest records. clinical_study needs an intervention-study cue (enrolled, randomised, placebo, open-label,
    "patients received" …); merely mentioning patients is not enough (lab papers test isolates "from patients").
    A laboratory / animal cue in the title wins over the abstract.
    """
    heads = {m.lower() for m in mesh or []}
    text = text or ""
    if title and _PRECLINICAL.search(title) and not _TRIAL.search(title):
        return "preclinical"
    trial = len(_TRIAL.findall(text))
    obs = len(_OBSERVATIONAL.findall(text))
    pre = len(_PRECLINICAL.findall(text)) + (2 if ("animals" in heads and "humans" not in heads) or heads & _CELL_MESH else 0)
    if trial and trial >= pre:
        return "clinical_study"
    if obs and obs >= pre:
        return "observational"
    if pre:
        return "preclinical"
    return "unclassified"


_RCT_TITLE = re.compile(r"\brandomi[sz]ed\b.*\b(?:trial|study)\b", re.I)


def review_level(title: str | None) -> str | None:
    for pat, level in _REVIEW_TITLE:
        if title and pat.search(title):
            return level
    return None


def classify(publication_types: list[str], mesh: list[str] | None = None, text: str | None = None,
             title: str | None = None) -> tuple[str, str]:
    """PubMed publication types (+ MeSH, title and abstract, when given) -> (evidence_type, evidence_level).

    Trial / review / case-report publication types decide first. Otherwise, when MeSH or text is given, a review design
    named in the title, then `study_design`, decide (so a mouse study is never "clinical_study").
    """
    pts = {p.lower() for p in publication_types}
    if "meta-analysis" in pts:
        return "review_evidence", "meta_analysis"
    if "systematic review" in pts:
        return "review_evidence", "systematic_review"
    if "randomized controlled trial" in pts:
        return "modern_clinical_evidence", "rct"
    if pts & {"clinical trial", "controlled clinical trial", "clinical trial, phase ii", "clinical trial, phase iii"}:
        return "modern_clinical_evidence", "clinical_study"
    if "case reports" in pts:
        return "pharmacovigilance", "case_report"
    if "observational study" in pts or "multicenter study" in pts:
        return "modern_clinical_evidence", "observational"
    if "review" in pts:
        return "review_evidence", "narrative_review"
    if mesh is not None or text is not None:
        if level := review_level(title):
            return "review_evidence", level
        if title and _RCT_TITLE.search(title):  # publication type "Randomized Controlled Trial" is added at indexing
            return "modern_clinical_evidence", "rct"
        return "modern_clinical_evidence", study_design(mesh, text, title)
    return "modern_clinical_evidence", "clinical_study"


def citation(rec: dict) -> str:
    authors = rec["authors"]
    who = (authors[0] + (" et al." if len(authors) > 1 else "")) if authors else "Anon."
    return f"{who} ({rec.get('year') or 'n.d.'}). {rec['title']} {rec.get('journal') or ''}. PMID:{rec['pmid']}".strip()
