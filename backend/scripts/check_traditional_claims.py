"""Compare the seed traditional claims with IMPPAT 2.0 therapeutic uses and store the result in claim_crosschecks.

    python -m scripts.check_traditional_claims

Supporting information for the team's review: it never changes curation_status (see app/ingest/claim_check.py).
"""

from collections import Counter

from app.ingest.claim_check import REFERENCE, run_check

LABEL = {
    "corroborated": "IMPPAT lists the same condition",
    "related_only": "IMPPAT lists only a related action / condition",
    "not_listed": "IMPPAT does not list this use",
    "plant_not_in_imppat": "plant not in IMPPAT",
    "formulation_not_in_imppat": "formulation (IMPPAT covers single plants)",
    "no_specific_use": "claim names no specific use",
    "unmapped_condition": "condition missing from TERM_MAP",
}

if __name__ == "__main__":
    rows = run_check()
    print(f"\n{'evidence_id':<32} {'treatment':<14} {'condition':<30} {'status':<26} {'breadth':<8} matched IMPPAT terms")
    for r in rows:
        terms = "; ".join(r["direct_terms"]) or ("(related) " + "; ".join(r["related_terms"]) if r["related_terms"] else "")
        if r["details"].get("constituents"):
            terms = "constituents: " + ", ".join(
                f"{c['plant']}={'direct' if c['direct'] else 'related' if c['related'] else 'none'}" for c in r["details"]["constituents"])
        b = f"{r['details']['breadth']}/{r['details']['n_conditions']}" if "breadth" in r["details"] else "-"
        print(f"{r['evidence_id']:<32} {r['treatment'][:14]:<14} {(r['condition'] or '-')[:30]:<30} {r['status']:<26} {b:<8} {terms}")
    print(f"\nSummary vs {REFERENCE}:")
    for status, n in Counter(r["status"] for r in rows).most_common():
        print(f"  {n:>3}  {status:<26} {LABEL[status]}")
    print("\nbreadth = how many of our conditions IMPPAT lists directly for that plant; a match on a plant listed for")
    print("most conditions says little. curation_status is unchanged: IMPPAT agreement is not pharmacopoeia verification.")
