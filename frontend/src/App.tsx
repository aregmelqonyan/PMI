import { AlertTriangle, FileStack, FlaskConical, Gauge, Layers3, RefreshCw } from "lucide-react";
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Link, NavLink, Navigate, Route, Routes, useLocation } from "react-router-dom";
import { api, connection } from "./api";
import { loadReviewer, saveReviewer } from "./format";
import DocumentsPage from "./pages/DocumentsPage";
import EvaluationPage from "./pages/EvaluationPage";
import PlaygroundPage from "./pages/PlaygroundPage";
import WorkspacePage from "./pages/WorkspacePage";

interface AppContextValue {
  reviewer: string;
  notify: (message: string, kind?: "info" | "error") => void;
}

const AppContext = createContext<AppContextValue>({ reviewer: "reviewer", notify: () => undefined });
export const useApp = () => useContext(AppContext);

function Provider({ reviewer, children }: { reviewer: string; children: (toast: ReactNode) => ReactNode }) {
  const [toast, setToast] = useState<{ message: string; kind: "info" | "error" } | null>(null);
  const timer = useRef<number>();
  const notify = useCallback((message: string, kind: "info" | "error" = "info") => {
    setToast({ message, kind });
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setToast(null), kind === "error" ? 7000 : 3500);
  }, []);
  const value = useMemo(() => ({ reviewer, notify }), [reviewer, notify]);
  const element = toast ? (
    <div className={`toast toast-${toast.kind}`} role="status">
      {toast.message}
    </div>
  ) : null;
  return <AppContext.Provider value={value}>{children(element)}</AppContext.Provider>;
}

/** Server status the reviewer must know about: a slow start, and storage that does not survive a restart. */
function StatusBanners() {
  const [waking, setWaking] = useState(false);
  const [ephemeral, setEphemeral] = useState(false);
  const [demo, setDemo] = useState(false);
  useEffect(() => connection.subscribe(setWaking), []);
  useEffect(() => {
    api.health().then((health) => {
      setEphemeral(health.storage === "ephemeral");
      setDemo(Boolean(health.demo));
    }, () => undefined);
  }, []);
  return (
    <>
      {demo && (
        <div className="banner banner-demo" role="note">
          <strong>DEMO</strong>
          <span>Synthetic documents and labels generated for demonstration. Numbers show the software working, not research results.</span>
        </div>
      )}
      {waking && (
        <div className="banner banner-info" role="status" aria-live="polite">
          <RefreshCw size={15} className="spin" />
          <span>Waking up the server. A free host sleeps when idle and can take up to a minute to start. Your request will continue automatically.</span>
        </div>
      )}
      {ephemeral && (
        <div className="banner banner-warn" role="note">
          <AlertTriangle size={15} />
          <span>
            Storage on this server is temporary: uploads, labels and review decisions are lost when it restarts or sleeps.{" "}
            <Link to="/documents#backup">Download a backup</Link> before you leave, and restore it next time.
          </span>
        </div>
      )}
    </>
  );
}

const NAV = [
  { to: "/documents", label: "Documents", icon: FileStack },
  { to: "/playground", label: "Try a sentence", icon: FlaskConical },
  { to: "/evaluation", label: "Evaluation", icon: Gauge },
];

export default function App() {
  const [reviewer, setReviewer] = useState(loadReviewer);
  const [version, setVersion] = useState<string | null>(null);
  // The review screen needs the width for the page, the list and the record: the sidebar shrinks to icons there.
  const compact = /^\/documents\/[^/]+/.test(useLocation().pathname);
  useEffect(() => {
    api.health().then((health) => setVersion(health.version), () => undefined);
  }, []);
  return (
    <Provider reviewer={reviewer.trim() || "reviewer"}>
      {(toast) => (
        <div className={`shell${compact ? " compact" : ""}`}>
          <aside className="rail">
            <div className="brand">
              <span className="brand-mark" aria-hidden>
                <Layers3 size={18} />
              </span>
              <div>
                <div className="brand-name">EngiReq-AI</div>
                <div className="brand-sub">Interim pilot</div>
              </div>
            </div>
            <span className="nav-label">Workspace</span>
            <nav aria-label="Main">
              {NAV.map(({ to, label, icon: Icon }) => (
                <NavLink key={to} to={to} title={label} className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}>
                  <Icon size={17} />
                  <span className="nav-text">{label}</span>
                </NavLink>
              ))}
            </nav>
            <span className="rail-avatar" title={`Reviewer: ${reviewer.trim() || "reviewer"} (change it on the Documents page)`} aria-hidden>
              {(reviewer.trim() || "R").slice(0, 2).toUpperCase()}
            </span>
            <div className="rail-foot">
              <label className="reviewer">
                <span>Reviewer</span>
                <input
                  value={reviewer}
                  maxLength={80}
                  onChange={(event) => {
                    setReviewer(event.target.value);
                    saveReviewer(event.target.value);
                  }}
                />
              </label>
              <p>Research prototype. Every record needs approval from a qualified engineer.</p>
              {version && <span className="rail-version">EngiReq-AI v{version}</span>}
            </div>
          </aside>
          <main className="content">
            <StatusBanners />
            <Routes>
              <Route path="/" element={<Navigate to="/documents" replace />} />
              <Route path="/documents" element={<DocumentsPage />} />
              <Route path="/documents/:id" element={<WorkspacePage />} />
              <Route path="/playground" element={<PlaygroundPage />} />
              <Route path="/evaluation" element={<EvaluationPage />} />
              <Route path="*" element={<Navigate to="/documents" replace />} />
            </Routes>
          </main>
          {toast}
        </div>
      )}
    </Provider>
  );
}
