import { Fragment, useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { ErrorBanner, Spinner, Stat } from "../components/ui";

export default function PrakritiPage() {
  const [datasets, setDatasets] = useState<any[]>([]);
  const [dataset, setDataset] = useState("demo_synthetic");
  const [res, setRes] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string | null>(null);

  useEffect(() => {
    api.prakritiDatasets().then((d) => {
      setDatasets(d);
      const real = d.find((x: any) => !x.is_synthetic);
      if (real) setDataset(real.dataset);
    }).catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    setRes(null);
    api.prakriti(dataset).then(setRes).catch((e) => setError(e.message));
  }, [dataset]);

  const axis = { fontSize: 11, fill: "var(--muted)" };

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Prakriti analytics</h1>
          <p>The Data Analysis Agent: chi-square tests with Cramér's V, plus Logistic Regression, Random Forest and XGBoost baselines. Findings are correlational only.</p>
        </div>
        <select value={dataset} onChange={(e) => setDataset(e.target.value)} aria-label="Dataset">
          {datasets.map((d) => <option key={d.dataset} value={d.dataset}>{d.dataset} (n={d.n}{d.is_synthetic ? ", synthetic" : ""})</option>)}
        </select>
      </div>
      <ErrorBanner error={error} />
      {res?.is_synthetic && (
        <div className="banner warn" style={{ marginBottom: "1rem" }}>
          <strong>Synthetic demo data.</strong> Prakriti200 is not publicly downloadable yet, so these numbers come from generated records
          that only demonstrate the pipeline. Import the real CSV with <code>python -m scripts.import_prakriti</code> before reporting any result.
        </div>
      )}
      {!res && !error && <div className="empty"><Spinner /></div>}
      {res && (
        <div className="stack">
          <div className="card grid grid-4">
            <Stat value={res.n} label="records" />
            {Object.entries(res.class_counts).map(([k, v]) => <Stat key={k} value={v as number} label={`${k} label`} />)}
          </div>
          <div className="grid grid-2">
            <div className="card">
              <h2>Baseline classifiers (stratified CV)</h2>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={res.models} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <CartesianGrid vertical={false} stroke="var(--border)" />
                  <XAxis dataKey="model" tick={axis} />
                  <YAxis domain={[0, 1]} tickFormatter={(v) => `${Math.round(v * 100)}%`} tick={axis} />
                  <Tooltip formatter={(v: number) => `${(v * 100).toFixed(1)}%`} />
                  <ReferenceLine y={res.majority_baseline} stroke="var(--accent)" strokeDasharray="4 4" label={{ value: "majority", fill: "var(--accent)", fontSize: 11, position: "insideTopRight" }} />
                  <Bar dataKey="accuracy_mean" name="accuracy" fill="var(--ayur)" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="f1_macro_mean" name="macro F1" fill="var(--modern)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="card">
              <h2>Random-forest feature importance</h2>
              <ResponsiveContainer width="100%" height={240}>
                <BarChart data={res.feature_importance.slice(0, 10)} layout="vertical" margin={{ left: 40, right: 10 }}>
                  <CartesianGrid horizontal={false} stroke="var(--border)" />
                  <XAxis type="number" tick={axis} />
                  <YAxis type="category" dataKey="feature" width={110} tick={axis} />
                  <Tooltip />
                  <Bar dataKey="importance" fill="var(--ayur)" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
          <div className="card">
            <h2>Feature ↔ Dosha associations</h2>
            <p className="small muted">{res.interpretation_note} Bonferroni-adjusted p-values account for {res.associations.length} tests.</p>
            <div className="table-wrap">
              <table>
                <thead><tr><th>Feature</th><th>Cramér's V</th><th>Strength</th><th className="num">χ²</th><th className="num">p</th><th className="num">p (Bonferroni)</th></tr></thead>
                <tbody>
                  {res.associations.map((a: any) => (
                    <Fragment key={a.feature}>
                      <tr className="clickable" onClick={() => setOpen(open === a.feature ? null : a.feature)}>
                        <td>{a.feature.replace(/_/g, " ")}</td>
                        <td><div className="row"><div className="bar" style={{ width: 120 }}><span style={{ width: `${Math.min(100, a.cramers_v * 100)}%` }} /></div>{a.cramers_v}</div></td>
                        <td><span className={`badge ${a.strength === "strong" ? "b-ok" : a.strength === "moderate" ? "b-ayur" : "b-neutral"}`}>{a.strength}</span></td>
                        <td className="num">{a.chi2}</td>
                        <td className="num">{a.p_value.toExponential(1)}</td>
                        <td className="num">{a.p_bonferroni < 1 ? a.p_bonferroni.toExponential(1) : "1"}</td>
                      </tr>
                      {open === a.feature && (
                        <tr>
                          <td colSpan={6}>
                            <table>
                              <thead><tr><th>Answer</th>{Object.keys(Object.values(a.crosstab)[0] as object).map((d) => <th key={d} className="num">{d}</th>)}</tr></thead>
                              <tbody>
                                {Object.entries(a.crosstab).map(([ans, row]: any) => (
                                  <tr key={ans}><td>{ans.replace(/_/g, " ")}</td>{Object.values(row).map((v: any, i) => <td key={i} className="num">{v}</td>)}</tr>
                                ))}
                              </tbody>
                            </table>
                          </td>
                        </tr>
                      )}
                    </Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </>
  );
}
