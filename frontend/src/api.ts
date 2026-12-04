export type Verdict = "SUPPORTED" | "PARTIAL" | "UNSUPPORTED" | "CONTRADICTED";

export interface Evidence {
  evidence_id: string;
  treatment: string;
  system: "ayurveda" | "modern";
  intended_use?: string | null;
  benefit?: string | null;
  adverse_effect?: string | null;
  contraindication?: string | null;
  interaction?: string | null;
  evidence_type: string;
  evidence_level: string;
  citation: string;
  page_section?: string | null;
  confidence: number;
  source: { id: number; type: string; title: string; url?: string | null; year?: number | null; pmid?: string | null; curation_status: string };
  text?: string | null;
  crosschecks?: Crosscheck[];
  display_label?: string;
  rank?: number;
  retrieved_by?: string;
  rerank_score?: number;
  retrieval_score?: number;
  safety_flag?: boolean;
  score?: number;
}

export interface Crosscheck {
  reference: string;
  status: string;
  direct_terms: string[];
  related_terms: string[];
  details: { breadth?: number; n_conditions?: number; constituents?: { plant: string; direct: string[]; related: string[] }[] };
  checked_at?: string | null;
  evidence_id?: string;
  treatment?: string;
  condition?: string | null;
}

export const CROSSCHECK_LABEL: Record<string, string> = {
  corroborated: "IMPPAT lists the same condition",
  related_only: "IMPPAT lists only a related action or condition",
  not_listed: "IMPPAT does not list this use",
  plant_not_in_imppat: "plant not in IMPPAT",
  formulation_not_in_imppat: "formulation: IMPPAT covers single plants",
  no_specific_use: "claim names no specific use",
  unmapped_condition: "condition not in the term map",
};

export interface ClaimOut {
  section: string;
  text: string;
  label?: string;
  evidence_ids: string[];
  verification: { verdict: Verdict; failure_type?: string | null; support_score?: number; rationale?: string; verifier?: string; post_hoc?: boolean };
}

export interface TraceStep { agent: string; summary: string; latency_ms: number; tokens?: number; output?: Record<string, unknown> }

export interface Interaction { treatment: string; drug: string; effect: string; evidence_id?: string; curation?: string; both_in_query: boolean }

export interface RunResult {
  run_id?: string;
  query: string;
  condition: string;
  intent?: string;
  mentions?: { canonical_name: string; entity_type: string; text: string }[];
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  llm_provider?: string;
  llm_model?: string | null;
  error?: string | null;
  trace: TraceStep[];
  report: {
    care_advice?: { urgent: string[]; urgent_message?: string | null; red_flags: { text: string; evidence_id: string }[]; notice: string } | null;
    summary: string;
    claims: ClaimOut[];
    evidence: Evidence[];
    safety?: { flagged_evidence_ids?: string[]; interactions?: Interaction[]; priority_interactions?: Interaction[] };
    graph_context?: { subject: string; relation: string; object: string; subject_type: string; object_type: string }[];
    history?: { attempt: number; draft: { claims: { text: string; evidence_ids: string[] }[] }; verdicts: ClaimOut["verification"][] }[];
    metrics: { claims?: number; supported?: number; partial?: number; unsupported?: number; claim_support_rate?: number; attempts?: number };
    disclaimer?: string;
  };
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      msg = j.detail ? (typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail)) : msg;
    } catch { /* not json */ }
    throw new Error(msg);
  }
  return r.json() as Promise<T>;
}

const json = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () => req<any>("/api/health"),
  stats: () => req<any>("/api/stats"),
  query: (query: string, condition: string) => req<RunResult>("/api/query", json({ query, condition })),
  runs: () => req<any[]>("/api/runs"),
  run: (id: string) => req<RunResult>(`/api/runs/${id}`),
  evidence: (p: Record<string, string | number | boolean | undefined>) => {
    const qs = new URLSearchParams();
    Object.entries(p).forEach(([k, v]) => v !== undefined && v !== "" && qs.set(k, String(v)));
    return req<{ total: number; items: Evidence[] }>(`/api/evidence?${qs}`);
  },
  evidenceDetail: (id: string) => req<Evidence>(`/api/evidence/${encodeURIComponent(id)}`),
  claimCrosscheck: () => req<Crosscheck[]>("/api/claims/crosscheck"),
  entities: (types: string[] = [], system?: string, limit = 500) => {
    const p = new URLSearchParams(types.map((t) => ["entity_type", t]));
    if (system) p.set("system", system);
    p.set("limit", String(limit));
    return req<any[]>(`/api/entities?${p}`);
  },
  graph: (ids: number[], depth: number) =>
    req<{ nodes: any[]; edges: any[] }>(`/api/graph?depth=${depth}${ids.map((i) => `&entity_id=${i}`).join("")}`),
  graphStats: () => req<any>("/api/graph/stats"),
  prakritiDatasets: () => req<any[]>("/api/prakriti/datasets"),
  prakriti: (dataset: string) => req<any>(`/api/prakriti/analysis?dataset=${dataset}`),
  evalQuestions: () => req<any[]>("/api/eval/questions"),
  updateQuestion: (id: number, body: unknown) => req<any>(`/api/eval/questions/${id}`, json(body, "PUT")),
  startEval: (condition: string, limit?: number) => req<any>("/api/eval/run", json({ condition, limit })),
  evalRuns: () => req<any[]>("/api/eval/runs"),
  evalRun: (id: number) => req<any>(`/api/eval/runs/${id}`),
  upload: (form: FormData) => req<any>("/api/ingest/upload", { method: "POST", body: form }),
  ingestPubmed: (body: unknown) => req<any>("/api/ingest/pubmed", json(body)),
};

export const TYPE_LABEL: Record<string, string> = {
  traditional_claim: "Traditional claim",
  modern_clinical_evidence: "Clinical evidence",
  review_evidence: "Review evidence",
  regulatory_label: "Regulatory label",
  pharmacovigilance: "Pharmacovigilance",
  clinical_guidance: "Clinical guidance",
  dataset_analysis: "Dataset analysis",
};
