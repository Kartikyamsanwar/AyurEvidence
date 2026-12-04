import { useEffect, useState } from "react";
import { api, CROSSCHECK_LABEL, Crosscheck, Evidence, TYPE_LABEL, Verdict } from "../api";

export function SystemBadge({ system }: { system: string }) {
  return <span className={`badge ${system === "ayurveda" ? "b-ayur" : "b-modern"}`}>{system === "ayurveda" ? "Ayurveda" : "Modern"}</span>;
}

export function TypeBadge({ type }: { type?: string | null }) {
  if (!type) return null;
  const cls = type === "clinical_guidance" ? "b-ok" : type === "traditional_claim" ? "b-ayur" : type === "pharmacovigilance" ? "b-bad" : type === "regulatory_label" ? "b-neutral" : "b-modern";
  return <span className={`badge ${cls}`}>{TYPE_LABEL[type] ?? type}</span>;
}

const VERDICT_CLASS: Record<Verdict, string> = { SUPPORTED: "b-ok", PARTIAL: "b-warn", UNSUPPORTED: "b-bad", CONTRADICTED: "b-bad" };
export const VERDICT_COLOR: Record<Verdict, string> = { SUPPORTED: "var(--ok)", PARTIAL: "var(--warn)", UNSUPPORTED: "var(--bad)", CONTRADICTED: "var(--bad)" };

export function VerdictBadge({ verdict, postHoc }: { verdict: Verdict; postHoc?: boolean }) {
  return (
    <span className={`badge ${VERDICT_CLASS[verdict]}`} title={postHoc ? "Measured after the fact; no verifier was in the loop for this condition" : undefined}>
      {verdict.toLowerCase()}
      {postHoc ? " · post-hoc" : ""}
    </span>
  );
}

export function CurationBadge({ status }: { status: string }) {
  if (status === "seed_unverified") return <span className="badge b-warn" title="Authored seed summary — verify against the pharmacopoeia">seed · unverified</span>;
  if (status === "verified") return <span className="badge b-ok">verified</span>;
  return null;
}

export function Stat({ value, label }: { value: React.ReactNode; label: string }) {
  return (
    <div className="stat">
      <span className="v">{value}</span>
      <span className="l">{label}</span>
    </div>
  );
}

export function Spinner() {
  return <span className="spinner" aria-label="loading" />;
}

export function ErrorBanner({ error }: { error?: string | null }) {
  if (!error) return null;
  return <div className="banner bad">{error}</div>;
}

export function EvidenceDrawer({ id, onClose }: { id: string | null; onClose: () => void }) {
  const [ev, setEv] = useState<Evidence | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => {
    if (!id) return;
    setEv(null);
    setErr(null);
    api.evidenceDetail(id).then(setEv).catch((e) => setErr(String(e.message ?? e)));
  }, [id]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  if (!id) return null;
  return (
    <>
      <div className="drawer-backdrop" onClick={onClose} />
      <aside className="drawer" role="dialog" aria-label={`Evidence ${id}`}>
        <div className="row">
          <code>{id}</code>
          <span className="spacer" />
          <button onClick={onClose}>Close</button>
        </div>
        <ErrorBanner error={err} />
        {!ev && !err && <div className="empty"><Spinner /></div>}
        {ev && (
          <div className="stack" style={{ marginTop: "0.8rem" }}>
            <div className="row">
              <SystemBadge system={ev.system} />
              <TypeBadge type={ev.evidence_type} />
              <span className="badge b-neutral">{ev.evidence_level.replace(/_/g, " ")}</span>
              <CurationBadge status={ev.source.curation_status} />
            </div>
            <h2 style={{ margin: 0 }}>{ev.treatment}{ev.intended_use ? ` → ${ev.intended_use}` : ""}</h2>
            <table>
              <tbody>
                {(["benefit", "adverse_effect", "contraindication", "interaction"] as const).map((f) =>
                  ev[f] ? (
                    <tr key={f}>
                      <th style={{ width: 140 }}>{f.replace("_", " ")}</th>
                      <td>{ev[f]}</td>
                    </tr>
                  ) : null,
                )}
                <tr><th>confidence</th><td>{ev.confidence}</td></tr>
                <tr><th>section</th><td>{ev.page_section ?? "—"}</td></tr>
              </tbody>
            </table>
            {ev.crosschecks?.map((x) => <CrosscheckNote key={x.reference} x={x} />)}
            <div>
              <h3>Passage</h3>
              <div className="passage">{ev.text}</div>
            </div>
            <div>
              <h3>Citation</h3>
              <p className="small" style={{ margin: 0 }}>{ev.citation}</p>
              {ev.source.url && (
                <p className="small"><a href={ev.source.url} target="_blank" rel="noreferrer">Open source ↗</a></p>
              )}
            </div>
          </div>
        )}
      </aside>
    </>
  );
}

export function CrosscheckNote({ x }: { x: Crosscheck }) {
  const terms = x.direct_terms.length ? x.direct_terms : x.related_terms;
  return (
    <div className={`banner ${x.status === "corroborated" ? "info" : "warn"}`}>
      <strong>{x.reference} cross-check:</strong> {CROSSCHECK_LABEL[x.status] ?? x.status}
      {terms.length > 0 && <> ({x.direct_terms.length ? "" : "related: "}{terms.join("; ")})</>}
      {x.details?.breadth != null && <> · IMPPAT lists this plant for {x.details.breadth}/{x.details.n_conditions} of our conditions</>}
      {x.details?.constituents && <> · constituents: {x.details.constituents.map((c) => `${c.plant} ${c.direct.length ? "✓" : c.related.length ? "~" : "–"}`).join(", ")}</>}
      <div className="small muted">Supporting information only: this does not verify the claim against the Ayurvedic Pharmacopoeia of India.</div>
    </div>
  );
}
