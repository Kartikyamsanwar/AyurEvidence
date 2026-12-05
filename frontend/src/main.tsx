import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes } from "react-router-dom";
import "./styles.css";
import AskPage from "./pages/Ask";
import EvidencePage from "./pages/Evidence";
import GraphPage from "./pages/Graph";
import PrakritiPage from "./pages/Prakriti";
import EvaluationPage from "./pages/Evaluation";
import DataPage from "./pages/Data";

const NAV = [
  { to: "/", label: "Ask", end: true },
  { to: "/evidence", label: "Evidence explorer" },
  { to: "/graph", label: "Knowledge graph" },
  { to: "/prakriti", label: "Prakriti analytics" },
  { to: "/evaluation", label: "Evaluation (A–D)" },
  { to: "/data", label: "Data & ingestion" },
];

function App() {
  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">A</div>
          <div>
            <div className="brand-name">AyurEvidence</div>
            <div className="brand-sub">Multi-agent evidence comparison</div>
          </div>
        </div>
        <nav className="nav" aria-label="Main navigation">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          Research prototype · Group G9
          <br />
          Not a diagnostic or prescribing tool.
        </div>
      </aside>
      <main className="main">
        <Routes>
          <Route path="/" element={<AskPage />} />
          <Route path="/runs/:runId" element={<AskPage />} />
          <Route path="/evidence" element={<EvidencePage />} />
          <Route path="/graph" element={<GraphPage />} />
          <Route path="/prakriti" element={<PrakritiPage />} />
          <Route path="/evaluation" element={<EvaluationPage />} />
          <Route path="/data" element={<DataPage />} />
        </Routes>
      </main>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </React.StrictMode>,
);
