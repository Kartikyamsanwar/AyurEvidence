import { useEffect, useMemo, useRef, useState } from "react";
import ForceGraph2D from "react-force-graph-2d";
import { api } from "../api";
import { ErrorBanner, Spinner } from "../components/ui";

const COLORS: Record<string, string> = {
  Plant: "#2f8a47", Formulation: "#7a5b1f", Phytochemical: "#9b6bd6", Condition: "#2a6fb0",
  Drug: "#c0392b", AdverseEffect: "#e67e22", Dosha: "#16a2a2", TherapeuticUse: "#8a8f98",
};

export default function GraphPage() {
  const [entities, setEntities] = useState<any[]>([]);
  const [selected, setSelected] = useState<number[]>([]);
  const [depth, setDepth] = useState(1);
  const [graph, setGraph] = useState<{ nodes: any[]; links: any[] }>({ nodes: [], links: [] });
  const [stats, setStats] = useState<any>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [hover, setHover] = useState<any>(null);
  const box = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(900);

  useEffect(() => {
    // Ayurvedic plants only (IMPPAT adds ~2,800 non-Ayurvedic plants), plus formulations, drugs and conditions
    Promise.all([api.entities(["plant"], "ayurveda", 5000), api.entities(["formulation", "drug", "condition"], undefined, 5000)])
      .then(([plants, rest]) => {
      const e = [...plants, ...rest];
      setEntities(e);
      const ash = e.find((x: any) => x.name === "Ashwagandha");
      if (ash) setSelected([ash.id]);
    }).catch((e) => setError(e.message));
    api.graphStats().then(setStats).catch(() => {});
    const ro = new ResizeObserver(() => box.current && setWidth(box.current.clientWidth));
    if (box.current) ro.observe(box.current);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    if (!selected.length) return;
    setLoading(true);
    api.graph(selected, depth)
      .then((g) => setGraph({ nodes: g.nodes.map((n) => ({ ...n })), links: g.edges.map((e) => ({ ...e })) }))
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  }, [selected, depth]);

  const groups = useMemo(() => {
    const g: Record<string, any[]> = {};
    entities.filter((e) => ["plant", "formulation", "drug", "condition"].includes(e.type)).forEach((e) => (g[e.type] ??= []).push(e));
    return g;
  }, [entities]);

  return (
    <>
      <div className="page-head">
        <div>
          <h1>Knowledge graph</h1>
          <p>A GRAYU-style Ayurveda graph in Neo4j (plants, formulations, phytochemicals, doshas) linked to modern drugs, conditions and adverse events.</p>
        </div>
        {stats && (
          <div className="small muted">
            {Object.values(stats.nodes as Record<string, number>).reduce((a, b) => a + b, 0)} nodes · {Object.values(stats.relationships as Record<string, number>).reduce((a, b) => a + b, 0)} relationships
          </div>
        )}
      </div>
      <div className="card row">
        <select multiple={false} value={selected[0] ?? ""} onChange={(e) => setSelected([Number(e.target.value)])} aria-label="Focus entity">
          {Object.entries(groups).map(([type, items]) => (
            <optgroup key={type} label={type}>
              {items.map((e) => <option key={e.id} value={e.id}>{e.name}{e.latin_name ? ` (${e.latin_name})` : ""}</option>)}
            </optgroup>
          ))}
        </select>
        <div className="seg">
          {[1, 2].map((d) => <button key={d} className={depth === d ? "on" : ""} onClick={() => setDepth(d)}>{d} hop{d > 1 ? "s" : ""}</button>)}
        </div>
        {loading && <Spinner />}
        <span className="spacer" />
        <div className="legend">{Object.entries(COLORS).map(([k, c]) => <span key={k}><i style={{ background: c }} />{k}</span>)}</div>
      </div>
      <div style={{ marginTop: "1rem" }}><ErrorBanner error={error} /></div>
      <div className="graph-box" ref={box} style={{ marginTop: "1rem", position: "relative" }}>
        <ForceGraph2D
          graphData={graph}
          width={width}
          height={560}
          nodeId="id"
          linkSource="source"
          linkTarget="target"
          nodeRelSize={5}
          linkDirectionalArrowLength={4}
          linkDirectionalArrowRelPos={1}
          linkColor={() => "rgba(120,120,120,0.45)"}
          onNodeHover={setHover}
          onNodeClick={(n: any) => setSelected([n.id])}
          nodeCanvasObject={(n: any, ctx, scale) => {
            const r = selected.includes(n.id) ? 8 : 5;
            ctx.beginPath();
            ctx.arc(n.x, n.y, r, 0, 2 * Math.PI);
            ctx.fillStyle = COLORS[n.label] ?? "#888";
            ctx.fill();
            const fs = Math.max(10 / scale, 2.5);
            ctx.font = `${fs}px Segoe UI, sans-serif`;
            ctx.fillStyle = getComputedStyle(document.body).color;
            ctx.textAlign = "center";
            ctx.fillText(n.name, n.x, n.y + r + fs);
          }}
          linkCanvasObjectMode={() => "after"}
          linkCanvasObject={(l: any, ctx, scale) => {
            if (scale < 1.6) return;
            const x = (l.source.x + l.target.x) / 2, y = (l.source.y + l.target.y) / 2;
            ctx.font = `${8 / scale}px Segoe UI`;
            ctx.fillStyle = "rgba(120,120,120,0.9)";
            ctx.textAlign = "center";
            ctx.fillText(l.type, x, y);
          }}
        />
        {hover && (
          <div className="card small" style={{ position: "absolute", top: 12, left: 12, maxWidth: 280 }}>
            <strong>{hover.name}</strong> <span className="muted">· {hover.label}</span>
            <div className="muted">Click to re-centre the graph on this node.</div>
          </div>
        )}
      </div>
      {graph.links.length > 0 && (
        <div className="card" style={{ marginTop: "1rem" }}>
          <h2>Relationships ({graph.links.length})</h2>
          <div className="table-wrap" style={{ maxHeight: 320, overflowY: "auto" }}>
            <table>
              <tbody>
                {graph.links.map((l: any, i) => {
                  const s = typeof l.source === "object" ? l.source : graph.nodes.find((n) => n.id === l.source);
                  const t = typeof l.target === "object" ? l.target : graph.nodes.find((n) => n.id === l.target);
                  const props = Object.entries(l.props ?? {}).filter(([, v]) => v !== null && v !== "" && v !== 0);
                  return (
                    <tr key={i}>
                      <td>{s?.name}</td><td className="mono small">{l.type}</td><td>{t?.name}</td>
                      <td className="small muted">{props.map(([k, v]) => `${k}: ${v}`).join(" · ")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </>
  );
}
