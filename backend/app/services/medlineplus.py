"""MedlinePlus Health Topics web service (U.S. National Library of Medicine; summaries are public domain).
https://medlineplus.gov/about/developers/webservices/
"""

import html
import re
import xml.etree.ElementTree as ET

import httpx

from app.ingest.chunking import split_sentences

URL = "https://wsearch.nlm.nih.gov/ws/query"

ADVICE = re.compile(r"\b(treat\w*|drink|rest|fluids?|medicine|medication|should|recommend\w*|important|avoid|take|"
                    r"over-the-counter|home|relie\w*|prevent\w*|help)\b", re.I)
RED_FLAG = re.compile(r"\b(call|contact|see (?:a|your) (?:doctor|health care provider)|seek|emergency|right away|"
                      r"immediately|urgent\w*|911|serious|severe|worse|lasts? (?:more|longer)|persist\w*)\b", re.I)


def _clean(markup: str) -> str:
    text = re.sub(r"<li>", "\n• ", markup)
    text = re.sub(r"</(p|ul|li)>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n\s*\n+", "\n", text)).strip()


def search(term: str, retmax: int = 3) -> list[dict]:
    r = httpx.get(URL, params={"db": "healthTopics", "term": term, "retmax": retmax}, timeout=30)
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for doc in root.iter("document"):
        fields: dict[str, list[str]] = {}
        for c in doc.findall("content"):
            fields.setdefault(c.get("name"), []).append(c.text or "")
        summary = _clean(html.unescape((fields.get("FullSummary") or [""])[0]))
        if not summary:
            continue
        out.append({
            "url": doc.get("url"),
            "title": _clean(html.unescape((fields.get("title") or [""])[0])),
            "alt_titles": [_clean(html.unescape(t)) for t in fields.get("altTitle", [])],
            "groups": fields.get("groupName", []),
            "summary": summary,
        })
    return out


def best_topic(term: str) -> dict | None:
    """Prefer an exact title / alt-title match, else the top-ranked topic."""
    topics = search(term)
    t = term.lower().strip()
    for tp in topics:
        if tp["title"].lower() == t or t in (a.lower() for a in tp["alt_titles"]):
            return tp
    return topics[0] if topics else None


def advice_sentences(text: str, n: int = 3) -> list[str]:
    # bullet lists ("Other causes include: • …") are descriptive, not advice
    sents = [s.strip() for s in split_sentences(text.replace("\n", " "))]
    return [s for s in sents if ADVICE.search(s) and "•" not in s and len(s.split()) >= 6][:n]


def red_flag_sentences(text: str, n: int = 3) -> list[str]:
    sents = [s.lstrip("• ").strip() for s in split_sentences(text.replace("\n", " "))]
    return [s for s in sents if RED_FLAG.search(s) and len(s.split()) >= 6][:n]
