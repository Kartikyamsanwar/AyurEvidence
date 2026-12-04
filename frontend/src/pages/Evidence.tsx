import { useEffect, useState } from "react";
import { api, Evidence, TYPE_LABEL } from "../api";
import { CurationBadge, ErrorBanner, EvidenceDrawer, Spinner, SystemBadge, TypeBadge } from "../components/ui";

const PAGE = 40;

export default function EvidencePage() {
  const [q, setQ] = useState("");
  const [system, setSystem] = useState("");
  const [type, setType] = useState("");
  const [semantic, setSemantic] = useState(false);
  const [offset, setOffset] = useState(0);
  const [data, setData] = useState<{ total: number; items: Evidence[] } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drawer, setDrawer] = useState<string | null>(null);

  function load(off = 0) {
    setLoading(true);
    setError(null);
    api.evidence({ q, system, evidence_type: type, semantic: semantic && q ? true : undefined, limit: PAGE, offset: off })
      .then((d) => { setData(d); setOffset(off); })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }

  useEffect(() => { load(0); }, [system, type]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Evidence explorer</h1>
          <p>Every row follows the fixed Evidence Schema: PostgreSQL holds the record, and its passage is a vector in Qdrant.</p>
        </div>
      </div>
      <form className="card row" onSubmit={(e) => { e.preventDefault(); load(0); }}>
        <input style={{ flex: 1, minWidth: 220 }} value={q} onChange={(e) => setQ(e.target.value)} placeholder={semantic ? "Semantic search (BGE + Qdrant)…" : "Filter by treatment, condition, citation…"} aria-label="Search evidence" />
        <select value={system} onChange={(e) => setSystem(e.target.value)} aria-label="System">
          <option value="">All systems</option>
          <option value="ayurveda">Ayurveda</option>
          <option value="modern">Modern</option>
        </select>
        <select value={type} onChange={(e) => setType(e.target.value)} aria-label="Evidence type">
          <option value="">All evidence types</option>
          {Object.entries(TYPE_LABEL).filter(([k]) => k !== "dataset_analysis").map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <label className="row small"><input type="checkbox" checked={semantic} onChange={(e) => setSemantic(e.target.checked)} /> semantic</label>
        <button className="primary">Search</button>
      </form>
      <div style={{ marginTop: "1rem" }}><ErrorBanner error={error} /></div>
      <div className="card" style={{ marginTop: "1rem" }}>
        <div className="row">
          <span className="muted small">{data ? `${data.total} items` : ""}</span>
          {loading && <Spinner />}
          <span className="spacer" />
          {!semantic && data && data.total > PAGE && (
            <>
              <button disabled={offset === 0} onClick={() => load(Math.max(0, offset - PAGE))}>← Prev</button>
              <span className="small muted">{offset + 1}–{Math.min(offset + PAGE, data.total)}</span>
              <button disabled={offset + PAGE >= data.total} onClick={() => load(offset + PAGE)}>Next →</button>
            </>
          )}
        </div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th>Evidence ID</th><th>Treatment</th><th>System</th><th>Type / level</th><th>Use / effect</th><th>Source</th>{semantic && <th className="num">Score</th>}</tr>
            </thead>
            <tbody>
              {data?.items.map((e) => (
                <tr key={e.evidence_id} className="clickable" onClick={() => setDrawer(e.evidence_id)}>
                  <td><code>{e.evidence_id}</code></td>
                  <td>{e.treatment}</td>
                  <td><SystemBadge system={e.system} /></td>
                  <td><TypeBadge type={e.evidence_type} /><div className="small muted">{e.evidence_level.replace(/_/g, " ")}</div></td>
                  <td className="small">{e.intended_use ?? e.adverse_effect ?? e.interaction?.slice(0, 80) ?? e.contraindication?.slice(0, 80) ?? "—"}</td>
                  <td className="small">{e.source.title.slice(0, 70)}{e.source.title.length > 70 ? "…" : ""} {e.source.year ? `(${e.source.year})` : ""} <CurationBadge status={e.source.curation_status} /></td>
                  {semantic && <td className="num">{e.score?.toFixed(3)}</td>}
                </tr>
              ))}
            </tbody>
          </table>
          {data && data.items.length === 0 && <div className="empty">No evidence matches.</div>}
        </div>
      </div>
      <EvidenceDrawer id={drawer} onClose={() => setDrawer(null)} />
    </>
  );
}
