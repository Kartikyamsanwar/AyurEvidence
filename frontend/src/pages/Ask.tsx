import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { api, ClaimOut, Evidence, RunResult } from "../api";
import { ErrorBanner, EvidenceDrawer, Spinner, Stat, TypeBadge, VERDICT_COLOR, VerdictBadge } from "../components/ui";

const EXAMPLES = [
  "I have a fever, what should I do?",
  "I have a headache and a mild cold",
  "Loose motions since yesterday, any remedy?",
  "How does Ashwagandha compare with modern treatment for stress and anxiety?",
  "Is turmeric as effective as ibuprofen for knee osteoarthritis?",
  "What are the safety concerns of Guduchi (Giloy)?",
  "Can I take Gudmar together with metformin for type 2 diabetes?",
  "Triphala versus lactulose for constipation",
  "Which Prakriti questionnaire features are associated with Pitta dosha?",
];

const CONDITIONS = [
  { id: "A", label: "A · LLM", hint: "Standard LLM, no retrieval" },
  { id: "B", label: "B · LLM+RAG", hint: "Single retrieval over merged corpus" },
  { id: "C", label: "C · Agents+RAG", hint: "Full agent pipeline, no verifier" },
  { id: "D", label: "D · +Verifier", hint: "Full pipeline + independent verifier (one retry)" },
];

const SECTION_TITLE: Record<string, string> = {
  guidance: "General guidance", ayurveda: "Ayurveda", modern: "Modern medicine", safety: "Safety & pharmacovigilance", comparison: "Comparison", analysis: "Data analysis",
};

export default function AskPage() {
  const { runId } = useParams();
  const nav = useNavigate();
  const [query, setQuery] = useState(EXAMPLES[0]);
  const [condition, setCondition] = useState("D");
  const [result, setResult] = useState<RunResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drawer, setDrawer] = useState<string | null>(null);
  const [recent, setRecent] = useState<any[]>([]);

  useEffect(() => {
    api.runs().then(setRecent).catch(() => {});
  }, [result]);

  useEffect(() => {
    if (!runId) return;
    setLoading(true);
    api.run(runId)
      .then((r) => { setResult(r); setQuery(r.query); setCondition(r.condition); })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [runId]);

  async function submit(e?: React.FormEvent) {
    e?.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const r = await api.query(query, condition);
      setResult(r);
      if (r.error) setError(r.error);
      if (r.run_id) nav(`/runs/${r.run_id}`, { replace: true });
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Ask the evidence</h1>
          <p>Ayurveda and modern evidence are retrieved separately, checked for safety, synthesised with a citation per claim, then verified independently.</p>
        </div>
      </div>

      <form className="card stack" onSubmit={submit}>
        <textarea rows={2} value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Ask a comparative, safety or Prakriti question…"
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(); } }} aria-label="Question" />
        <div className="examples">
          {EXAMPLES.map((x) => <button type="button" key={x} onClick={() => setQuery(x)}>{x}</button>)}
        </div>
        <div className="row">
          <div className="seg" role="radiogroup" aria-label="Experimental condition">
            {CONDITIONS.map((c) => (
              <button type="button" key={c.id} className={condition === c.id ? "on" : ""} title={c.hint} onClick={() => setCondition(c.id)}>{c.label}</button>
            ))}
          </div>
          <span className="small muted">{CONDITIONS.find((c) => c.id === condition)?.hint}</span>
          <span className="spacer" />
          <button className="primary" disabled={loading}>{loading ? <><Spinner /> Running agents…</> : "Run"}</button>
        </div>
      </form>

      <div style={{ marginTop: "1rem" }}><ErrorBanner error={error} /></div>

      {result && <Report result={result} openEvidence={setDrawer} />}

      {!result && !loading && recent.length > 0 && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <h2>Recent runs</h2>
          <table>
            <thead><tr><th>Question</th><th>Cond.</th><th>Intent</th><th className="num">Support</th><th className="num">Latency</th></tr></thead>
            <tbody>
              {recent.slice(0, 10).map((r) => (
                <tr key={r.id} className="clickable" onClick={() => nav(`/runs/${r.id}`)}>
                  <td>{r.query}</td><td>{r.condition}</td><td>{r.intent ?? "—"}</td>
                  <td className="num">{r.metrics?.claim_support_rate != null ? `${Math.round(r.metrics.claim_support_rate * 100)}%` : "—"}</td>
                  <td className="num">{(r.latency_ms / 1000).toFixed(1)}s</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <EvidenceDrawer id={drawer} onClose={() => setDrawer(null)} />
    </>
  );
}

function Report({ result, openEvidence }: { result: RunResult; openEvidence: (id: string) => void }) {
  const { report } = result;
  const m = report.metrics ?? {};
  const ORDER = ["guidance", "ayurveda", "modern", "safety", "comparison", "analysis"];
  const bySection = Object.fromEntries(Object.entries(report.claims.reduce<Record<string, ClaimOut[]>>((acc, c) => {
    (acc[c.section] ??= []).push(c);
    return acc;
  }, {})).sort(([a], [b]) => (ORDER.indexOf(a) + 99) % 99 - (ORDER.indexOf(b) + 99) % 99));
  const care = report.care_advice;
  const ev = report.evidence ?? [];
  const ayur = ev.filter((e) => e.system === "ayurveda" && !e.safety_flag);
  const modern = ev.filter((e) => e.system === "modern" && !e.safety_flag);
  const safety = ev.filter((e) => e.safety_flag);
  const interactions = report.safety?.interactions ?? [];

  return (
    <div className="stack" style={{ marginTop: "1rem" }}>
      <div className="card">
        <div className="grid grid-4">
          <Stat value={m.claims ?? 0} label="claims" />
          <Stat value={m.claim_support_rate != null ? `${Math.round(m.claim_support_rate * 100)}%` : "—"} label="claims supported by cited evidence" />
          <Stat value={`${(result.latency_ms / 1000).toFixed(1)}s`} label={`latency · ${result.prompt_tokens + result.completion_tokens} tokens`} />
          <Stat value={m.attempts ?? 1} label={`synthesis attempt(s) · ${result.llm_provider}${result.llm_model ? ` / ${result.llm_model}` : ""}`} />
        </div>
      </div>

      {care?.urgent_message && (
        <div className="banner bad" role="alert"><strong>Seek medical help now. </strong>{care.urgent_message}</div>
      )}
      {care && (
        <div className="card care">
          <h2>When to see a doctor</h2>
          {care.red_flags.length > 0 && (
            <ul>
              {care.red_flags.map((f, i) => (
                <li key={i}>{f.text} <button type="button" className="chip" onClick={() => openEvidence(f.evidence_id)}>{f.evidence_id}</button></li>
              ))}
            </ul>
          )}
          <p className="small muted" style={{ margin: 0 }}>{care.notice}</p>
        </div>
      )}

      {(report.safety?.priority_interactions?.length ?? 0) > 0 && (
        <div className="banner bad">
          <strong>Interaction warning: </strong>
          {report.safety!.priority_interactions!.map((i) => `${i.treatment} + ${i.drug}: ${i.effect}`).join(" · ")}
        </div>
      )}

      <div className="card">
        <div className="row"><h2 style={{ margin: 0 }}>Comparative report</h2><span className="badge b-neutral">condition {result.condition}</span>{result.intent && <span className="badge b-neutral">intent: {result.intent}</span>}</div>
        <p>{report.summary}</p>
        {Object.entries(bySection).map(([section, claims]) => (
          <div key={section} style={{ marginTop: "0.8rem" }}>
            <h3>{SECTION_TITLE[section] ?? section}</h3>
            {claims.map((c, i) => (
              <div className="claim" key={i}>
                <span className="verdict-dot" style={{ background: VERDICT_COLOR[c.verification.verdict] }} />
                <div>
                  <p className="claim-text">{c.text}</p>
                  <div className="row small">
                    <VerdictBadge verdict={c.verification.verdict} postHoc={c.verification.post_hoc} />
                    <TypeBadge type={c.label} />
                    {c.evidence_ids.length === 0 && <span className="badge b-bad">no citation</span>}
                    {c.evidence_ids.map((id) => (
                      id.startsWith("DATASET-") ? <span key={id} className="chip">{id}</span> :
                        <button type="button" key={id} className="chip" onClick={() => openEvidence(id)}>{id}</button>
                    ))}
                    {c.verification.failure_type && <span className="muted">· {c.verification.failure_type.replace(/_/g, " ")}</span>}
                  </div>
                  {c.verification.rationale && <div className="small muted">{c.verification.rationale}</div>}
                </div>
              </div>
            ))}
          </div>
        ))}
        {report.claims.length === 0 && <div className="empty">No claims were produced.</div>}
        {report.disclaimer && <p className="small muted" style={{ marginTop: "1rem" }}>{report.disclaimer}</p>}
      </div>

      {ev.length > 0 && (
        <div className="grid grid-3">
          <EvidenceColumn title="Ayurveda evidence" cls="col-ayur" items={ayur} open={openEvidence} />
          <EvidenceColumn title="Modern medicine evidence" cls="col-modern" items={modern} open={openEvidence} />
          <EvidenceColumn title="Safety evidence" cls="col-safety" items={safety} open={openEvidence}
            extra={interactions.length > 0 && (
              <div style={{ marginTop: "0.6rem" }}>
                <h3>Known interactions</h3>
                {interactions.map((i, k) => (
                  <div key={k} className="small ev"><strong>{i.treatment} + {i.drug}</strong>: {i.effect}
                    {i.evidence_id && <> <button type="button" className="chip" onClick={() => openEvidence(i.evidence_id!)}>{i.evidence_id}</button></>}
                    {i.curation === "seed_unverified" && <> <span className="badge b-warn" title="From the curated seed knowledge, not yet linked to a literature source">seed · unverified</span></>}
                  </div>
                ))}
              </div>
            )} />
        </div>
      )}

      <div className="grid grid-2">
        <div className="card">
          <h2>Agent trace</h2>
          <ol className="trace">
            {result.trace.map((s, i) => (
              <li key={i}>
                <div className="row"><strong>{s.agent}</strong><span className="small muted">{s.latency_ms} ms{s.tokens ? ` · ${s.tokens} tok` : ""}</span></div>
                <div className="small muted">{s.summary}</div>
              </li>
            ))}
          </ol>
        </div>
        <div className="card">
          <h2>Knowledge-graph context</h2>
          {(report.graph_context?.length ?? 0) === 0 ? <div className="small muted">No graph facts for this query.</div> : (
            <div className="table-wrap" style={{ maxHeight: 360, overflowY: "auto" }}>
              <table>
                <tbody>
                  {report.graph_context!.slice(0, 40).map((f, i) => (
                    <tr key={i}><td>{f.subject}</td><td className="mono small">{f.relation}</td><td>{f.object} <span className="muted small">({f.object_type})</span></td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="small"><Link to="/graph">Open the knowledge graph →</Link></p>
        </div>
      </div>

      {(report.history?.length ?? 0) > 0 && (
        <div className="card">
          <h2>Verifier feedback loop</h2>
          <p className="small muted">Claims rejected on the first attempt, which were sent back to the Synthesis agent once:</p>
          {report.history!.map((h) => (
            <div key={h.attempt}>
              <h3>Attempt {h.attempt}</h3>
              {h.draft.claims.map((c, i) => h.verdicts[i] && h.verdicts[i].verdict !== "SUPPORTED" && (
                <div key={i} className="small ev"><VerdictBadge verdict={h.verdicts[i].verdict} /> {c.text} <span className="muted">— {h.verdicts[i].rationale}</span></div>
              ))}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function EvidenceColumn({ title, cls, items, open, extra }: { title: string; cls: string; items: Evidence[]; open: (id: string) => void; extra?: React.ReactNode }) {
  return (
    <div className={`card ${cls}`}>
      <h2>{title} <span className="muted small">({items.length})</span></h2>
      {items.length === 0 && <div className="small muted">None retrieved.</div>}
      {items.map((e) => (
        <div className="ev" key={e.evidence_id}>
          <div className="row small">
            <button type="button" className="chip" onClick={() => open(e.evidence_id)}>{e.evidence_id}</button>
            <TypeBadge type={e.evidence_type} />
            {e.source.curation_status === "seed_unverified" && <span className="badge b-warn">unverified</span>}
          </div>
          <div className="ev-title">{e.treatment}{e.intended_use ? ` → ${e.intended_use}` : ""}</div>
          <div className="small muted">{e.citation.slice(0, 140)}{e.citation.length > 140 ? "…" : ""}</div>
          {e.rerank_score != null && <div className="small muted">relevance {e.rerank_score.toFixed(2)} · {e.retrieved_by}</div>}
        </div>
      ))}
      {extra}
    </div>
  );
}
