import React, { useCallback, useEffect, useState } from "react";
import { selfTest } from "./api.js";
import { Notice, jobRunning } from "./components.jsx";
import DecryptFlow from "./flows/Decrypt.jsx";
import EncryptFlow from "./flows/Encrypt.jsx";
import FilesPage from "./flows/Files.jsx";
import { KeypairFlow, KeysHome, KeystoreFlow } from "./flows/Keys.jsx";
import { WorkspaceProvider } from "./workspace.jsx";

const NAVIGATION = [["/encrypt", "Encrypt"], ["/decrypt", "Decrypt"], ["/keys", "Keys"], ["/files", "Files"]];

function parseHash() {
  const [path, query] = window.location.hash.replace(/^#/, "").split("?");
  return { path: path || "/", query: new URLSearchParams(query), key: window.location.hash };
}

function Home() {
  return <section className="page">
    <header className="step-heading home-heading">
      <h1>What do you want to do?</h1>
    </header>
    <div className="task-grid">
      <a className="task" href="#/encrypt"><strong>Encrypt</strong><span>Protect a message or file with a shared secret or someone's public key.</span></a>
      <a className="task" href="#/decrypt"><strong>Decrypt</strong><span>Open an encrypted file you received or made earlier.</span></a>
      <a className="task" href="#/keys"><strong>Manage keys</strong><span>Create a keypair so people can encrypt files for you, or a keystore to protect your keys.</span></a>
    </div>
  </section>;
}

function Route({ route, navigate }) {
  switch (route.path) {
    case "/": return <Home />;
    case "/encrypt": return <EncryptFlow key={route.key} presetKey={route.query.get("key")} navigate={navigate} />;
    case "/decrypt": return <DecryptFlow key={route.key} presetFile={route.query.get("file")} navigate={navigate} />;
    case "/keys": return <KeysHome navigate={navigate} />;
    case "/keys/new": return <KeypairFlow navigate={navigate} />;
    case "/keys/keystore": return <KeystoreFlow navigate={navigate} />;
    case "/files": return <FilesPage navigate={navigate} />;
    default: return <Home />;
  }
}

/** A running job can't be cancelled, and leaving loses its result, including a generated secret. */
function confirmLeavingJob(event) {
  if (!event.target.closest("a") || !jobRunning()) return;
  if (!window.confirm("This job is still running and can't be cancelled. If you leave, you won't see its result. Leave anyway?")) {
    event.preventDefault();
    event.stopPropagation();
  }
}

export default function App() {
  const [route, setRoute] = useState(parseHash);
  const [health, setHealth] = useState("checking");

  useEffect(() => {
    const onChange = () => setRoute(parseHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);

  useEffect(() => {
    selfTest().then((body) => setHealth(body.passed ? "ok" : "failed")).catch(() => setHealth("failed"));
  }, []);

  const navigate = useCallback((path) => { window.location.hash = path; }, []);
  const section = `/${route.path.split("/")[1]}`;

  return <WorkspaceProvider>
    <div className="app">
      <header className="topbar" onClickCapture={confirmLeavingJob}>
        <a className="brand" href="#/">VEINN</a>
        <nav aria-label="Main">
          {NAVIGATION.map(([path, label]) => <a key={path} href={`#${path}`} aria-current={section === path ? "page" : undefined}>{label}</a>)}
        </nav>
      </header>
      <main>
        {health === "failed" && <Notice kind="error" title="VEINN's self-test failed">The server isn't working correctly, so operations may fail. Check the server's terminal output.</Notice>}
        <Route route={route} navigate={navigate} />
      </main>
      <footer className="site-footer">Research prototype. VEINN's security has not been established, so don't rely on it to protect real secrets.</footer>
    </div>
  </WorkspaceProvider>;
}
