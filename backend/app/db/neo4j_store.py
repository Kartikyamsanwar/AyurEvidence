"""Neo4j knowledge graph (GRAYU-style Ayurveda graph joined to modern drug / ADR nodes).

Node labels : Plant, Formulation, Phytochemical, Condition, Drug, AdverseEffect, Dosha, TherapeuticUse, Evidence
              (every entity node also carries the shared label :Entity, so lookups by eid use one index)
Node key    : `eid` == entities.id in PostgreSQL (Evidence nodes use `evidence_id`)
Relations   :
  (Formulation)-[:CONTAINS]->(Plant)
  (Plant)-[:HAS_CONSTITUENT]->(Phytochemical)
  (Plant|Formulation)-[:TRADITIONALLY_USED_FOR]->(Condition|TherapeuticUse)   # IMPPAT 2.0 + curated seed
  (Plant|Formulation)-[:STUDIED_FOR]->(Condition)          # modern clinical evidence on an Ayurvedic treatment
  (Drug)-[:INDICATED_FOR]->(Condition)
  (Plant|Formulation|Drug)-[:HAS_ADVERSE_EVENT {reports}]->(AdverseEffect)
  (Plant|Formulation)-[:INTERACTS_WITH {effect}]->(Drug)
  (Plant|Formulation)-[:PACIFIES]->(Dosha)
  (Evidence)-[:ABOUT]->(any entity)
"""

from functools import lru_cache

from neo4j import Driver, GraphDatabase

from app.config import get_settings

LABELS = {
    "plant": "Plant",
    "formulation": "Formulation",
    "phytochemical": "Phytochemical",
    "condition": "Condition",
    "drug": "Drug",
    "adverse_effect": "AdverseEffect",
    "dosha": "Dosha",
    "therapeutic_use": "TherapeuticUse",
}
BATCH = 5000  # rows per UNWIND, keeps transactions small on an 8 GB laptop


@lru_cache
def driver() -> Driver:
    s = get_settings()
    return GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))


def run(cypher: str, **params) -> list[dict]:
    with driver().session() as session:
        return [r.data() for r in session.run(cypher, **params)]


def _batches(rows: list[dict]):
    for i in range(0, len(rows), BATCH):
        yield rows[i : i + BATCH]


def ensure_constraints() -> None:
    for label in [*LABELS.values(), "Entity"]:
        run(f"CREATE CONSTRAINT {label.lower()}_eid IF NOT EXISTS FOR (n:{label}) REQUIRE n.eid IS UNIQUE")
    run("CREATE CONSTRAINT evidence_id IF NOT EXISTS FOR (e:Evidence) REQUIRE e.evidence_id IS UNIQUE")
    # graphs built before the :Entity label existed
    run("MATCH (n) WHERE n.eid IS NOT NULL AND NOT n:Entity SET n:Entity")


def upsert_entities(rows: list[dict]) -> None:
    """rows: {eid, entity_type, name, latin_name, sanskrit_name, system}"""
    by_label: dict[str, list[dict]] = {}
    for r in rows:
        by_label.setdefault(LABELS[r["entity_type"]], []).append(r)
    for label, items in by_label.items():
        for chunk in _batches(items):
            run(
                f"UNWIND $rows AS r MERGE (n:{label} {{eid: r.eid}}) SET n:Entity, "
                "n.name = r.name, n.latin_name = r.latin_name, n.sanskrit_name = r.sanskrit_name, n.system = r.system",
                rows=chunk,
            )


def upsert_relations(rel_type: str, rows: list[dict]) -> None:
    """rows: {src, dst, props} using entity ids; labels are resolved by eid."""
    for chunk in _batches(rows):
        run(
            f"UNWIND $rows AS r MATCH (a:Entity {{eid: r.src}}) MATCH (b:Entity {{eid: r.dst}}) "
            f"MERGE (a)-[rel:{rel_type}]->(b) SET rel += r.props",
            rows=chunk,
        )


def upsert_evidence_links(rows: list[dict]) -> None:
    """rows: {evidence_id, evidence_type, system, entity_ids}"""
    for chunk in _batches(rows):
        run(
            "UNWIND $rows AS r MERGE (e:Evidence {evidence_id: r.evidence_id}) "
            "SET e.evidence_type = r.evidence_type, e.system = r.system "
            "WITH e, r UNWIND r.entity_ids AS eid MATCH (n:Entity {eid: eid}) MERGE (e)-[:ABOUT]->(n)",
            rows=chunk,
        )


def _label(var: str) -> str:
    """Primary label of a node, ignoring the shared :Entity label."""
    return f"[l IN labels({var}) WHERE l <> 'Entity'][0]"


# IMPPAT adds dozens of constituents / uses per plant; list curated and clinical relations first
def _rel_order(var: str = "r") -> str:
    return f"CASE type({var}) WHEN 'HAS_CONSTITUENT' THEN 2 WHEN 'TRADITIONALLY_USED_FOR' THEN 1 ELSE 0 END"


def neighbourhood(eids: list[int], depth: int = 1, limit: int = 150) -> dict:
    """Subgraph around the given entities, for the UI and the Ayurveda agent."""
    depth = max(1, min(depth, 2))
    rows = run(
        f"MATCH (n:Entity) WHERE n.eid IN $eids "
        f"MATCH p = (n)-[*1..{depth}]-(m) WHERE NOT m:Evidence "
        # don't walk *through* hub nodes (a common sugar is a constituent of thousands of plants)
        "AND all(x IN nodes(p)[1..-1] WHERE NOT (x:Phytochemical OR x:TherapeuticUse OR x:Evidence)) "
        f"WITH p, last(relationships(p)) AS lr ORDER BY length(p), {_rel_order('lr')} LIMIT $limit "
        "UNWIND relationships(p) AS r "
        "WITH DISTINCT r WITH r, startNode(r) AS a, endNode(r) AS b "
        f"RETURN a, {_label('a')} AS al, type(r) AS t, properties(r) AS props, b, {_label('b')} AS bl",
        eids=eids,
        limit=limit,
    )
    nodes: dict[int, dict] = {}
    edges = []
    for r in rows:
        for node, label in ((r["a"], r["al"]), (r["b"], r["bl"])):
            nodes[node["eid"]] = {"id": node["eid"], "label": label, "name": node.get("name")}
        edges.append({"source": r["a"]["eid"], "target": r["b"]["eid"], "type": r["t"], "props": r["props"]})
    return {"nodes": list(nodes.values()), "edges": edges}


def graph_facts(eids: list[int]) -> list[dict]:
    """Flat (subject, relation, object) facts used as structured context by the Ayurveda agent."""
    return run(
        "MATCH (a)-[r]->(b) WHERE (a.eid IN $eids OR b.eid IN $eids) AND NOT a:Evidence "
        f"RETURN a.name AS subject, {_label('a')} AS subject_type, type(r) AS relation, "
        f"b.name AS object, {_label('b')} AS object_type, properties(r) AS props ORDER BY {_rel_order()} LIMIT 200",
        eids=eids,
    )


def stats() -> dict:
    nodes = run(f"MATCH (n) RETURN {_label('n')} AS label, count(*) AS c")
    rels = run("MATCH ()-[r]->() RETURN type(r) AS type, count(*) AS c")
    return {"nodes": {r["label"]: r["c"] for r in nodes}, "relationships": {r["type"]: r["c"] for r in rels}}


def reset() -> None:
    run("MATCH (n) DETACH DELETE n")
