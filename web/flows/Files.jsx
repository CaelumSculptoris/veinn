import React, { useState } from "react";
import { deleteFile, downloadUrl } from "../api.js";
import { DropZone, Notice, Working } from "../components.jsx";
import { KEM_LABELS, formatAge, formatSize } from "../lib.js";
import { useWorkspace } from "../workspace.jsx";

const GROUPS = [
  ["Encrypted files", ["ciphertext", "incomplete"]],
  ["Keys and keystores", ["public_key", "private_key", "keystore"]],
  ["Other files", ["other"]],
];

function describe(file) {
  const size = formatSize(file.size);
  switch (file.type) {
    case "ciphertext": return `${size} with its key file · encrypted ${formatAge(file.ciphertext.encrypted_at)} · ${file.ciphertext.method === "seed" ? "shared secret" : "private key"}`;
    case "incomplete": return `Missing ${file.missing}, so it can't be decrypted yet`;
    case "public_key": return `Public key · ${KEM_LABELS[file.kem] || file.kem}`;
    case "private_key": return `Private key, unencrypted · ${KEM_LABELS[file.kem] || file.kem}`;
    case "keystore": return `Keystore · ${file.entries.length} ${file.entries.length === 1 ? "entry" : "entries"}`;
    default: return `${size} · added ${formatAge(file.modified)}`;
  }
}

function deleteWarning(file) {
  if (file.type === "keystore") return "Every key and secret in it will be lost.";
  if (file.type === "private_key") return "Files encrypted to this key can't be opened without it.";
  if (file.type === "ciphertext") return `This also deletes ${file.sidecar}.`;
  return "This can't be undone.";
}

function FileRow({ file, navigate, refresh, onProblem }) {
  const [confirming, setConfirming] = useState(false);
  const remove = async () => {
    try {
      await deleteFile(file.name);
      await refresh();
    } catch (error) {
      setConfirming(false);
      onProblem(error.message);
    }
  };
  return <li>
    <div className="file-main"><code>{file.name}</code><small>{describe(file)}</small></div>
    {confirming
      ? <div className="confirm" role="group" aria-label={`Delete ${file.name}?`}>
          <small>{deleteWarning(file)}</small>
          <div className="row">
            <button type="button" className="button button-danger" onClick={remove}>Delete</button>
            <button type="button" className="button button-quiet" onClick={() => setConfirming(false)} autoFocus>Keep</button>
          </div>
        </div>
      : <div className="row">
          {file.type === "ciphertext" && <button type="button" className="button button-quiet" onClick={() => navigate(`/decrypt?file=${encodeURIComponent(file.name)}`)}>Decrypt</button>}
          {file.type === "ciphertext"
            ? <a className="button button-quiet" href={downloadUrl(file.name, { bundle: true })}>Download</a>
            : <a className="button button-quiet" href={downloadUrl(file.name)}>Download</a>}
          <button type="button" className="button button-quiet" onClick={() => setConfirming(true)}>Delete</button>
        </div>}
  </li>;
}

export default function FilesPage({ navigate }) {
  const { files, path, loaded, error, refresh, upload } = useWorkspace();
  const [busy, setBusy] = useState(false);
  const [problems, setProblems] = useState([]);

  const add = async (fileList) => {
    setBusy(true);
    setProblems((await upload(fileList)).errors);
    setBusy(false);
  };

  return <section className="page">
    <header className="step-heading">
      <h1>Files</h1>
      <p>Everything VEINN creates or receives stays in this folder on the server{path && <>: <code>{path}</code></>}.</p>
    </header>
    {busy ? <Working label="Adding to the workspace" /> : <DropZone onFiles={add} label="Add files" hint="or drop them here, up to 64 MB each" multiple />}
    {problems.map((problem) => <Notice key={problem} kind="error">{problem}</Notice>)}
    {error && <Notice kind="error">{error}</Notice>}
    {loaded && !error && files.length === 0 && <p className="empty">The workspace is empty. Files you encrypt, decrypt, or add appear here.</p>}
    {GROUPS.map(([title, types]) => {
      const group = files.filter((file) => types.includes(file.type));
      return group.length > 0 && <div key={title}>
        <h2>{title}</h2>
        <ul className="file-list">{group.map((file) => <FileRow key={file.name} file={file} navigate={navigate} refresh={refresh}
          onProblem={(message) => setProblems([message])} />)}</ul>
      </div>;
    })}
  </section>;
}
