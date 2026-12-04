"""Entity recognition + terminology normalisation with spaCy PhraseMatcher.

Maps Sanskrit / Latin / English / brand names onto canonical entities from PostgreSQL,
e.g. "Withania somnifera", "Ashwagandha", "winter cherry" -> entity Ashwagandha.
"""

import re
import threading
from dataclasses import dataclass

import spacy
from spacy.matcher import PhraseMatcher
from sqlalchemy import func, select

from app.db.models import Entity, EntitySynonym
from app.db.postgres import session_scope


MAX_CHEMICAL_TERM = 40
# graph-only entity types: IMPPAT therapeutic-use terms ("disease", "chronic", "metabolism") are not text concepts
UNMATCHED_TYPES = {"therapeutic_use"}

# literature=True (abstracts, labels): lay synonyms that help patients' questions ("stress", "gas", "temperature")
# but in scientific text usually mean something else (oxidative stress, gas chromatography, extraction temperature)
LAY_ONLY_CONDITION_TERMS = {
    "stress", "tension", "worry", "nervousness", "temperature", "high temperature", "gas", "acidity", "cardiac", "cold",
    "thyroid", "oral health", "ra", "bp", "weakness", "vitality", "low energy", "feeling sick", "rash",
}
_FALSE_FRIENDS = re.compile(
    r"\b(?:oxidative|nitrosative|ER|endoplasmic reticulum|heat|salt|drought|abiotic|osmotic|cellular|thermal|shear|"
    r"carbonyl|replicative|genotoxic|metabolic)\s+stress\b"
    r"|\bgas[- ]chromatograph\w*|\b(?:cold|hot)[- ](?:water|press\w*|extract\w*|maceration|plasma)\b"
    r"|\b(?:room|incubation|storage|extraction|reaction|annealing|transition|melting|drying)\s+temperatures?\b",
    re.I,
)


@dataclass
class Mention:
    entity_id: int
    entity_type: str
    canonical_name: str
    system: str | None
    text: str


class Terminology:
    def __init__(self):
        self.nlp = spacy.blank("en")
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
        self.entities: dict[int, Entity] = {}
        self._lock = threading.Lock()
        self.loaded = False
        self.n_entities = 0

    def load(self) -> None:
        with self._lock, session_scope() as s:
            self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")
            self.entities = {e.id: e for e in s.scalars(select(Entity))}
            terms: dict[int, set[str]] = {eid: set() for eid in self.entities}
            for e in self.entities.values():
                for t in (e.canonical_name, e.latin_name, e.sanskrit_name):
                    if t:
                        terms[e.id].add(t)
            for eid, syn in s.execute(select(EntitySynonym.entity_id, EntitySynonym.synonym)):
                terms.setdefault(eid, set()).add(syn)
            for eid, ts in terms.items():
                if self.entities[eid].entity_type in UNMATCHED_TYPES:
                    continue
                long_ok = self.entities[eid].entity_type != "phytochemical"  # skip IUPAC-style names (IMPPAT)
                patterns = [self.nlp.make_doc(t) for t in ts if len(t) > 2 and (long_ok or len(t) <= MAX_CHEMICAL_TERM)]
                if patterns:
                    self.matcher.add(str(eid), patterns)
            self.n_entities = len(self.entities)
            self.loaded = True

    def ensure_current(self) -> None:
        """Reload when entities were added since the last load (e.g. by a bulk importer in this process)."""
        with session_scope() as s:
            n = s.scalar(select(func.count()).select_from(Entity))
        if not self.loaded or n != self.n_entities:
            self.load()

    def extract(self, text: str, *, literature: bool = False) -> list[Mention]:
        """Entity mentions, one per entity, longest span first. `literature=True` is for abstracts and labels:
        false-friend phrases are masked and lay-only condition synonyms are ignored."""
        if not self.loaded:
            self.load()
        if literature:
            text = _FALSE_FRIENDS.sub(lambda m: " " * len(m.group()), text)
        doc = self.nlp.make_doc(text)
        spans = [(int(self.nlp.vocab.strings[mid]), doc[a:b]) for mid, a, b in self.matcher(doc)]
        if literature:
            spans = [(eid, sp) for eid, sp in spans if not (
                self.entities[eid].entity_type == "condition" and sp.text.lower() in LAY_ONLY_CONDITION_TERMS)]
        # longest match wins on overlaps; entities sharing the exact same span (the plant Haridra and the compound
        # Curcumin both answer to "curcumin") are all kept
        spans.sort(key=lambda x: (x[1].start, -(x[1].end - x[1].start)))
        out, taken, accepted, seen = [], set(), set(), set()
        for eid, span in spans:
            if eid in seen:
                continue
            key = (span.start, span.end)
            if key not in accepted and any(i in taken for i in range(span.start, span.end)):
                continue
            taken.update(range(span.start, span.end))
            accepted.add(key)
            seen.add(eid)
            e = self.entities[eid]
            out.append(Mention(eid, e.entity_type, e.canonical_name, e.system, span.text))
        return out


_instance: Terminology | None = None


def terminology() -> Terminology:
    global _instance
    if _instance is None:
        _instance = Terminology()
    return _instance
