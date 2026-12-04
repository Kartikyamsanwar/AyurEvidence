import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { ErrorBanner, Spinner } from "../components/ui";

const METRICS: [string, string, boolean][] = [
  ["claim_support_rate", "Claim support", true],
  ["hallucination_rate", "Hallucination", false],
  ["correct_but_ungrounded_rate", "Correct-but-ungrounded", false],
  ["citation_precision", "Citation precision", true],
  ["citation_recall", "Citation recall", true],
  ["retrieval_recall", "Retrieval recall", true],
  ["evidence_classification_accuracy", "Evidence classification", true],
  ["adverse_effect_recall", "Adverse-effect recall", true],
];
const COND_COLOR: Record<string, string> = { A: "#9aa198", B: "#b5651d", C: "#24557a", D: "#2f6b3a" };

export default function EvaluationPage() {
  const [runs, setRuns] = useState<any[]>([]);
  const [questions, setQuestions] = useState<any[]>([]);
  const [limit, setLimit] = useState(8);
  const [error, setError] = useState<string | null>(null);
  const [detail, setDetail] = useState<any>(null);
  const [editing, setEditing] = useState<any>(null);

  const refresh = () => api.evalRuns().then(setRuns).catch((e) => setError(e.message));
  useEffect(() => {
    refresh();
    api.evalQuestions().then(setQuestions).catch((e) => setError(e.message));
    const t = setInterval(refresh, 5000);
    return () => clearInterval(t);
  }, []);

  const latest = useMemo(() => {
    const by: Record<string, any> = {};
    runs.filter((r) => r.status === "completed").forEach((r) => { if (!by[r.condition]) by[r.condition] = r; });
    return by;
  }, [runs]);

  const chart = METRICS.map(([key, label]) => {
    const row: any = { metric: label };
    Object.entries(latest).forEach(([c, r]) => { row[c] = r.summary?.[key] ?? null; });
    return row;
  });
  const running = runs.some((r) => r.status === "running");

  async function start(c: string) {
    setError(null);
    try { await api.startEval(c, limit); refresh(); } catch (e: any) { setError(e.message); }
  }

  async function saveQuestion() {
    await api.updateQuestion(editing.id, {
      gold_evidence_ids: editing.gold_evidence_ids, gold_facts: editing.gold_facts,
      gold_adverse_effects: editing.gold_adverse_effects, annotation_status: editing.annotation_status, annotator: editing.annotator,
    });
    setQuestions(await api.evalQuestions());
    setEditing(null);
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Evaluation: four conditions</h1>
          <p>A: Standard LLM · B: LLM + RAG · C: Multi-agent + RAG · D: Multi-agent + RAG + independent verifier. The headline metric is the correct-but-ungrounded rate.</p>
        </div>
      </div>
      <div className="card row">
        <span>Questions per run</span>
        <input type="number" min={1} max={questions.length || 100} value={limit} onChange={(e) => setLimit(Number(e.target.value))} style={{ width: 80 }} />
        {["A", "B", "C", "D"].map((c) => <button key={c} disabled={running} onClick={() => start(c)}>Run {c}</button>)}
        {running && <><Spinner /><span className="small muted">evaluation running…</span></>}
      </div>
      <div style={{ marginTop: "1rem" }}><ErrorBanner error={error} /></div>
      {Object.keys(latest).length > 0 && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <h2>Latest completed run per condition</h2>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={chart} margin={{ top: 10, right: 10, left: 0, bottom: 40 }}>
              <CartesianGrid vertical={false} stroke="var(--border)" />
              <XAxis dataKey="metric" angle={-20} textAnchor="end" interval={0} tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={{ fontSize: 11, fill: "var(--muted)" }} />
              <Tooltip formatter={(v: number) => (v == null ? "—" : `${(v * 100).toFixed(1)}%`)} />
              <Legend verticalAlign="top" />
              {Object.keys(latest).sort().map((c) => <Bar key={c} dataKey={c} name={`Condition ${c}`} fill={COND_COLOR[c]} radius={[3, 3, 0, 0]} />)}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      <div className="card" style={{ marginTop: "1rem" }}>
        <h2>Evaluation runs</h2>
        <div className="table-wrap">
          <table>
            <thead><tr><th>#</th><th>Cond.</th><th>Status</th><th>LLM</th><th className="num">Qs</th>{METRICS.slice(0, 4).map(([, l]) => <th key={l} className="num">{l}</th>)}<th className="num">Latency</th><th className="num">Tokens</th></tr></thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.id} className="clickable" onClick={() => api.evalRun(r.id).then(setDetail)}>
                  <td>{r.id}</td><td><strong>{r.condition}</strong></td>
                  <td><span className={`badge ${r.status === "completed" ? "b-ok" : "b-warn"}`}>{r.status}</span></td>
                  <td className="small">{r.llm_provider}{r.llm_model ? ` / ${r.llm_model}` : ""}</td>
                  <td className="num">{r.completed_questions}/{r.config?.n_questions ?? "?"}</td>
                  {METRICS.slice(0, 4).map(([k]) => <td key={k} className="num">{fmt(r.summary?.[k])}</td>)}
                  <td className="num">{r.summary?.latency_ms ? `${(r.summary.latency_ms / 1000).toFixed(1)}s` : "—"}</td>
                  <td className="num">{r.summary?.tokens != null ? Math.round(r.summary.tokens) : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {runs.length === 0 && <div className="empty">No evaluation runs yet. Start one above, or run <code>python -m scripts.run_eval</code>.</div>}
        </div>
      </div>
      {detail && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <div className="row"><h2 style={{ margin: 0 }}>Run #{detail.id}: condition {detail.condition}</h2><span className="spacer" /><button onClick={() => setDetail(null)}>Close</button></div>
          <div className="table-wrap">
            <table>
              <thead><tr><th>Question</th>{METRICS.map(([, l]) => <th key={l} className="num">{l}</th>)}</tr></thead>
              <tbody>
                {detail.results.map((r: any, i: number) => (
                  <tr key={i}><td className="small"><a href={`/runs/${r.run_id}`}>{r.question}</a></td>{METRICS.map(([k]) => <td key={k} className="num">{fmt(r.metrics[k])}</td>)}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
      <div className="card" style={{ marginTop: "1rem" }}>
        <h2>Gold-label question set ({questions.length})</h2>
        <p className="small muted">The seeder auto-drafts these labels. Review each one (gold evidence IDs, facts, adverse effects) and mark it <em>team_reviewed</em> before reporting results.</p>
        <div className="table-wrap">
          <table>
            <thead><tr><th>Question</th><th>Type</th><th className="num">Gold IDs</th><th>Status</th><th /></tr></thead>
            <tbody>
              {questions.map((q) => (
                <tr key={q.id}>
                  <td className="small">{q.question}</td><td>{q.query_type}</td><td className="num">{q.gold_evidence_ids.length}</td>
                  <td><span className={`badge ${q.annotation_status === "team_reviewed" ? "b-ok" : "b-warn"}`}>{q.annotation_status}</span></td>
                  <td><button onClick={() => setEditing({ ...q })}>Review</button></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      {editing && (
        <>
          <div className="drawer-backdrop" onClick={() => setEditing(null)} />
          <aside className="drawer stack" role="dialog" aria-label="Edit gold labels">
            <h2>Review gold labels</h2>
            <p className="small">{editing.question}</p>
            <label className="stack small">Gold evidence IDs (one per line)
              <textarea rows={6} value={editing.gold_evidence_ids.join("\n")} onChange={(e) => setEditing({ ...editing, gold_evidence_ids: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean) })} />
            </label>
            <label className="stack small">Gold facts (one per line)
              <textarea rows={6} value={editing.gold_facts.join("\n")} onChange={(e) => setEditing({ ...editing, gold_facts: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean) })} />
            </label>
            <label className="stack small">Gold adverse effects (one per line)
              <textarea rows={3} value={editing.gold_adverse_effects.join("\n")} onChange={(e) => setEditing({ ...editing, gold_adverse_effects: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean) })} />
            </label>
            <div className="row">
              <input placeholder="Annotator" value={editing.annotator ?? ""} onChange={(e) => setEditing({ ...editing, annotator: e.target.value })} />
              <select value={editing.annotation_status} onChange={(e) => setEditing({ ...editing, annotation_status: e.target.value })}>
                <option value="auto_draft">auto_draft</option>
                <option value="team_reviewed">team_reviewed</option>
              </select>
            </div>
            <div className="row"><button className="primary" onClick={saveQuestion}>Save</button><button onClick={() => setEditing(null)}>Cancel</button></div>
          </aside>
        </>
      )}
    </>
  );
}

function fmt(v: unknown) {
  return typeof v === "number" ? `${(v * 100).toFixed(0)}%` : "—";
}
