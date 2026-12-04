import { useEffect, useState } from "react";
import { api, CROSSCHECK_LABEL, Crosscheck, TYPE_LABEL } from "../api";
import { ErrorBanner, Spinner, Stat } from "../components/ui";

export default function DataPage() {
  const [health, setHealth] = useState<any>(null);
  const [stats, setStats] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadRes, setUploadRes] = useState<any>(null);
  const [pm, setPm] = useState({ query: "", treatment: "", system: "ayurveda", condition: "", retmax: 5 });
  const [pmRes, setPmRes] = useState<any>(null);
  const [pmBusy, setPmBusy] = useState(false);

  const load = () => {
    api.health().then(setHealth).catch((e) => setError(e.message));
    api.stats().then(setStats).catch(() => {});
  };
  useEffect(load, []);

  async function upload(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setUploading(true);
    setUploadRes(null);
    setError(null);
    try {
      setUploadRes(await api.upload(new FormData(e.currentTarget)));
      load();
    } catch (err: any) { setError(err.message); } finally { setUploading(false); }
  }

  async function pubmed(e: React.FormEvent) {
    e.preventDefault();
    setPmBusy(true);
    setPmRes(null);
    setError(null);
    try {
      setPmRes(await api.ingestPubmed({ ...pm, condition: pm.condition || null }));
      load();
    } catch (err: any) { setError(err.message); } finally { setPmBusy(false); }
  }

  const db = (name: string, h: any, detail: string) => (
    <div className="card">
      <div className="row"><h3 style={{ margin: 0 }}>{name}</h3><span className="spacer" /><span className={`badge ${h?.ok ? "b-ok" : "b-bad"}`}>{h ? (h.ok ? "online" : "offline") : "…"}</span></div>
      <div className="small muted" style={{ marginTop: "0.3rem" }}>{h?.ok ? detail : h?.error}</div>
    </div>
  );

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Data & ingestion</h1>
          <p>Database health, corpus statistics, and the document ingestion pipeline: PDF/HTML → text → chunks → metadata → embeddings.</p>
        </div>
        <button onClick={load}>Refresh</button>
      </div>
      <ErrorBanner error={error} />
      <div className="grid grid-4">
        {db("PostgreSQL", health?.postgres, `${health?.postgres?.evidence_items ?? 0} evidence items`)}
        {db("Qdrant", health?.qdrant, `${health?.qdrant?.points ?? 0} vectors`)}
        {db("Neo4j", health?.neo4j, `${Object.values(health?.neo4j?.nodes ?? {}).reduce((a: number, b: any) => a + b, 0)} nodes`)}
        <div className="card">
          <div className="row"><h3 style={{ margin: 0 }}>LLM</h3><span className="spacer" /><span className={`badge ${health?.llm?.provider === "offline" ? "b-warn" : "b-ok"}`}>{health?.llm?.provider ?? "…"}</span></div>
          <div className="small muted" style={{ marginTop: "0.3rem" }}>{health?.llm?.provider === "offline" ? "Extractive synthesis + heuristic verifier. Add GROQ_API_KEY to .env for LLM runs." : health?.llm?.model}</div>
        </div>
      </div>
      {stats && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <div className="grid grid-4">
            <Stat value={stats.evidence_items} label="evidence items" />
            <Stat value={stats.sources} label="sources" />
            <Stat value={stats.entities} label="terminology entities" />
            <Stat value={stats.safety_signals} label="safety signals" />
          </div>
          <div className="grid grid-3" style={{ marginTop: "1rem" }}>
            <Breakdown title="Evidence by type" data={stats.evidence_by_type} labels={TYPE_LABEL} />
            <Breakdown title="Sources by type" data={stats.sources_by_type} />
            <Breakdown title="Entities by type" data={stats.entities_by_type} />
            <Breakdown title="Evidence by level" data={stats.evidence_by_level} />
            <Breakdown title="Evaluation questions by dataset" data={stats.eval_questions_by_dataset} />
          </div>
          {stats.unverified_seed_sources > 0 && (
            <div className="banner warn" style={{ marginTop: "1rem" }}>
              {stats.unverified_seed_sources} traditional-claim sources are <strong>seed summaries</strong> marked <code>seed_unverified</code>.
              Check them against the Ayurvedic Pharmacopoeia of India and classical texts, then set <code>curation_status = 'verified'</code>.
            </div>
          )}
        </div>
      )}
      {stats?.dataset_imports?.length > 0 && <DatasetImports rows={stats.dataset_imports} />}
      {stats?.claim_crosscheck && Object.keys(stats.claim_crosscheck).length > 0 && <ClaimCrosscheckPanel summary={stats.claim_crosscheck} />}
      <div className="grid grid-2" style={{ marginTop: "1rem" }}>
        <form className="card stack" onSubmit={upload}>
          <h2>Upload a document</h2>
          <p className="small muted">For example a public-domain classical-text translation, an AYUSH monograph or a review article (PDF, HTML or TXT). Chunks that mention a known treatment become evidence items.</p>
          <input type="file" name="file" accept=".pdf,.html,.htm,.txt" required />
          <input name="title" placeholder="Title" required />
          <div className="row">
            <input name="authors" placeholder="Authors" style={{ flex: 1 }} />
            <input name="year" type="number" placeholder="Year" style={{ width: 100 }} />
          </div>
          <input name="url" placeholder="Source URL (optional)" />
          <div className="row">
            <select name="system" defaultValue="ayurveda"><option value="ayurveda">Ayurveda</option><option value="modern">Modern</option></select>
            <select name="evidence_type" defaultValue="traditional_claim">
              {Object.entries(TYPE_LABEL).filter(([k]) => k !== "dataset_analysis").map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
            <select name="evidence_level" defaultValue="classical_text">
              {["classical_text", "pharmacopoeia", "systematic_review", "meta_analysis", "rct", "clinical_study", "observational", "case_report", "narrative_review", "regulatory_label"].map((l) => <option key={l} value={l}>{l.replace(/_/g, " ")}</option>)}
            </select>
          </div>
          <button className="primary" disabled={uploading}>{uploading ? <><Spinner /> Ingesting…</> : "Ingest"}</button>
          {uploadRes && <div className="banner info">{JSON.stringify(uploadRes)}</div>}
        </form>
        <form className="card stack" onSubmit={pubmed}>
          <h2>Add PubMed evidence</h2>
          <p className="small muted">Runs an NCBI E-utilities query and stores each abstract as schema-conformant evidence (classified by publication type).</p>
          <input value={pm.query} onChange={(e) => setPm({ ...pm, query: e.target.value })} placeholder='PubMed query, e.g. Withania somnifera[tiab] AND sleep[tiab]' required />
          <div className="row">
            <input value={pm.treatment} onChange={(e) => setPm({ ...pm, treatment: e.target.value })} placeholder="Treatment (e.g. Ashwagandha)" required style={{ flex: 1 }} />
            <input value={pm.condition} onChange={(e) => setPm({ ...pm, condition: e.target.value })} placeholder="Condition (optional)" style={{ flex: 1 }} />
          </div>
          <div className="row">
            <select value={pm.system} onChange={(e) => setPm({ ...pm, system: e.target.value })}><option value="ayurveda">Ayurveda</option><option value="modern">Modern</option></select>
            <input type="number" min={1} max={20} value={pm.retmax} onChange={(e) => setPm({ ...pm, retmax: Number(e.target.value) })} style={{ width: 80 }} aria-label="Max results" />
            <button className="primary" disabled={pmBusy}>{pmBusy ? <><Spinner /> Fetching…</> : "Fetch & index"}</button>
          </div>
          {pmRes && <div className="banner info">Found {pmRes.found}; added {pmRes.added.length}: {pmRes.added.join(", ") || "none (already present)"}</div>}
        </form>
      </div>
    </>
  );
}

function Breakdown({ title, data, labels }: { title: string; data: Record<string, number>; labels?: Record<string, string> }) {
  const max = Math.max(1, ...Object.values(data ?? {}));
  return (
    <div>
      <h3>{title}</h3>
      {Object.entries(data ?? {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
        <div key={k} className="row small" style={{ marginBottom: "0.3rem" }}>
          <span style={{ width: 140 }}>{labels?.[k] ?? k.replace(/_/g, " ")}</span>
          <div className="bar" style={{ flex: 1 }}><span style={{ width: `${(v / max) * 100}%` }} /></div>
          <span className="num" style={{ width: 40 }}>{v}</span>
        </div>
      ))}
    </div>
  );
}

function DatasetImports({ rows }: { rows: any[] }) {
  const fmt = (v: any) => (typeof v === "number" ? v.toLocaleString() : String(v));
  return (
    <div className="card" style={{ marginTop: "1rem" }}>
      <h2>Bulk datasets</h2>
      <p className="small muted">Every bulk import is recorded with its source, licence and citation. Rerunning an importer skips rows already stored.</p>
      <div style={{ overflowX: "auto" }}>
        <table>
          <thead><tr><th>Dataset</th><th>Counts</th><th>Licence</th><th>Updated</th></tr></thead>
          <tbody>
            {rows.map((d) => {
              const { queries, ...flat } = d.counts ?? {};
              return (
                <tr key={d.key}>
                  <td style={{ minWidth: 200 }}>
                    <a href={d.url} target="_blank" rel="noreferrer">{d.name}</a>
                    <div className="small muted">{d.version}</div>
                    <div className="small muted" title={d.citation}>{d.citation?.slice(0, 90)}{d.citation?.length > 90 ? "…" : ""}</div>
                  </td>
                  <td className="small">
                    {Object.entries(flat).map(([k, v]) => <div key={k}>{k.replace(/_/g, " ")}: <span className="num">{fmt(v)}</span></div>)}
                    {queries && Object.entries(queries).map(([label, q]: [string, any]) => (
                      <div key={label} className="muted">{label}: <span className="num">{fmt(q.in_corpus ?? 0)}</span> in corpus of {fmt(q.available ?? "?")} available</div>
                    ))}
                    {d.notes && <div className="muted">{d.notes}</div>}
                  </td>
                  <td className="small" style={{ maxWidth: 260 }}>{d.licence}</td>
                  <td className="small muted">{d.updated_at?.slice(0, 10)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ClaimCrosscheckPanel({ summary }: { summary: Record<string, number> }) {
  const [rows, setRows] = useState<Crosscheck[] | null>(null);
  const [open, setOpen] = useState(false);
  useEffect(() => {
    if (open && !rows) api.claimCrosscheck().then(setRows).catch(() => setRows([]));
  }, [open, rows]);
  return (
    <div className="card" style={{ marginTop: "1rem" }}>
      <div className="row">
        <h2 style={{ margin: 0 }}>Seed traditional claims vs IMPPAT 2.0</h2>
        <span className="spacer" />
        <button onClick={() => setOpen(!open)}>{open ? "Hide claims" : "Show claims"}</button>
      </div>
      <p className="small muted">
        Each seed claim checked against IMPPAT therapeutic uses using a hand-reviewed term map. This is supporting
        information for the team's review, not verification. Claims stay <code>seed_unverified</code> until checked
        against the Ayurvedic Pharmacopoeia of India. <em>Breadth</em> is how many of our conditions IMPPAT lists
        for that plant; a match on a broadly listed plant says little.
      </p>
      <div className="row small" style={{ flexWrap: "wrap", gap: "0.5rem" }}>
        {Object.entries(summary).sort((a, b) => b[1] - a[1]).map(([k, v]) => (
          <span key={k} className={`badge ${k === "corroborated" ? "b-ok" : k === "related_only" ? "b-warn" : "b-neutral"}`}>
            {v} · {CROSSCHECK_LABEL[k] ?? k}
          </span>
        ))}
      </div>
      {open && (
        <div style={{ overflowX: "auto", marginTop: "0.8rem" }}>
          {!rows ? <Spinner /> : (
            <table>
              <thead><tr><th>Claim</th><th>Treatment → condition</th><th>Result</th><th>Breadth</th><th>IMPPAT terms</th></tr></thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.evidence_id}>
                    <td><code>{r.evidence_id}</code></td>
                    <td>{r.treatment} → {r.condition ?? "—"}</td>
                    <td className="small">{CROSSCHECK_LABEL[r.status] ?? r.status}</td>
                    <td className="num">{r.details?.breadth != null ? `${r.details.breadth}/${r.details.n_conditions}` : "—"}</td>
                    <td className="small">
                      {r.direct_terms.join("; ")}
                      {!r.direct_terms.length && r.related_terms.length > 0 && <span className="muted">related: {r.related_terms.join("; ")}</span>}
                      {r.details?.constituents && <span className="muted">constituents: {r.details.constituents.map((c) => `${c.plant} ${c.direct.length ? "✓" : c.related.length ? "~" : "–"}`).join(", ")}</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}
    </div>
  );
}
