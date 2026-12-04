"""Tests for the seed-claim vs IMPPAT cross-check (no databases)."""

import json

from app.ingest import claim_check as cc
from app.ingest.seed import KNOWLEDGE


def test_every_seed_condition_has_a_reviewed_map_entry():
    k = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    assert {c["name"] for c in k["conditions"]} <= set(cc.TERM_MAP)


def test_tiers_are_disjoint_and_exact():
    for cond, m in cc.TERM_MAP.items():
        assert not (m["direct"] & m["related"]), cond
    # direction-ambiguous / too-broad terms are deliberately not counted
    assert "lactation" not in cc.TERM_MAP["Lactation insufficiency"]["direct"] | cc.TERM_MAP["Lactation insufficiency"]["related"]
    assert "stress, physiological" not in cc.TERM_MAP["Stress and anxiety"]["direct"]
    assert "mental disorders" not in cc.TERM_MAP["Stress and anxiety"]["related"]


def test_claim_status_tiers():
    uses = {"anxiety", "tonics", "fever", "arthritis"}
    assert cc.claim_status("Stress and anxiety", "plant", uses) == ("corroborated", ["anxiety"], [])
    assert cc.claim_status("General weakness", "plant", uses) == ("related_only", [], ["tonics"])
    assert cc.claim_status("Osteoarthritis", "plant", uses) == ("related_only", [], ["arthritis"])
    assert cc.claim_status("Insomnia", "plant", uses) == ("not_listed", [], [])
    assert cc.claim_status("Insomnia", "plant", None) == ("plant_not_in_imppat", [], [])
    assert cc.claim_status("Constipation", "formulation", None) == ("formulation_not_in_imppat", [], [])
    assert cc.claim_status(None, "formulation", None) == ("no_specific_use", [], [])
    assert cc.claim_status("Gout", "plant", uses) == ("unmapped_condition", [], [])


def test_no_substring_or_fuzzy_matching():
    # "stress, physiological" contains "stress" and "anxiety-like" contains "anxiety": neither may count
    assert cc.claim_status("Stress and anxiety", "plant", {"stress, physiological", "anxiety-like behaviour"})[0] == "not_listed"
    assert cc.claim_status("Type 2 diabetes", "plant", {"diabetes insipidus", "diabetes mellitus, type 1"})[0] == "not_listed"


def test_breadth_and_unknown_terms():
    # direct hits only: Fever, Respiratory disorders, Constipation ("cough" is merely related for Common cold; "tonics" related)
    assert cc.breadth({"fever", "cough", "constipation", "tonics"}) == 3
    vocab = {t for m in cc.TERM_MAP.values() for tier in m.values() for t in tier}
    assert cc.unknown_map_terms(vocab) == []
    assert cc.unknown_map_terms(vocab - {"heartburn"}) == ["heartburn"]
