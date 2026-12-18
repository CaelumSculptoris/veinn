import React, { useEffect, useId, useRef, useState } from "react";
import { formatDuration, formatSize } from "./lib.js";
import { useWorkspace } from "./workspace.jsx";

export function Notice({ kind = "info", title, children }) {
  return <div className={`notice notice-${kind}`} role={kind === "error" ? "alert" : undefined}>
    {title && <strong>{title}</strong>}
    {children && <div>{children}</div>}
  </div>;
}

export function Field({ label, hint, error, children, ...props }) {
  const id = useId();
  return <div className="field">
    <label htmlFor={id}>{label}</label>
    {children ? React.cloneElement(children, { id }) : <input id={id} {...props} />}
    {hint && <small>{hint}</small>}
    {error && <small className="field-error">{error}</small>}
  </div>;
}

export function SecretField({ label, hint, value, onChange, autoComplete = "off" }) {
  const id = useId();
  const [visible, setVisible] = useState(false);
  return <div className="field">
    <label htmlFor={id}>{label}</label>
    <div className="input-with-action">
      <input id={id} type={visible ? "text" : "password"} value={value} onChange={(event) => onChange(event.target.value)}
        autoComplete={autoComplete} spellCheck={false} />
      <button type="button" className="button button-quiet" onClick={() => setVisible(!visible)}>{visible ? "Hide" : "Show"}</button>
    </div>
    {hint && <small>{hint}</small>}
  </div>;
}

export function Choice({ name, checked, onChange, title, description, badge, disabled, children }) {
  return <div className={`choice ${checked ? "choice-on" : ""} ${disabled ? "choice-disabled" : ""}`}>
    <label>
      <input type="radio" name={name} checked={checked} onChange={onChange} disabled={disabled} />
      <span className="choice-copy">
        <span className="choice-title">{title}{badge && <em>{badge}</em>}</span>
        {description && <small>{description}</small>}
      </span>
    </label>
    {checked && children && <div className="choice-detail">{children}</div>}
  </div>;
}

export function Segments({ label, value, onChange, options }) {
  return <div className="segments" role="group" aria-label={label}>
    {options.map(([key, text]) => <button type="button" key={key} aria-pressed={value === key} onClick={() => onChange(key)}>{text}</button>)}
  </div>;
}

export function CopyButton({ text, label = "Copy" }) {
  const [state, setState] = useState("idle");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setState("copied");
    } catch {
      setState("failed");
    }
    setTimeout(() => setState("idle"), 2000);
  };
  return <button type="button" className="button button-quiet" onClick={copy}>
    {state === "copied" ? "Copied" : state === "failed" ? "Copy failed" : label}
  </button>;
}

export function Wizard({ title, steps, current, onJump, complete, children }) {
  const heading = useRef(null);
  const first = useRef(true);
  useEffect(() => {
    if (first.current) { first.current = false; return; }
    heading.current?.focus();
    window.scrollTo({ top: 0 });
  }, [current, complete]);
  return <section className="wizard">
    <p className="eyebrow">{title}</p>
    <ol className="stepper">
      {steps.map((step, index) => {
        const done = complete || index < current;
        const active = !complete && index === current;
        return <li key={step} className={active ? "step-active" : done ? "step-done" : ""} aria-current={active ? "step" : undefined}>
          {done && !complete
            ? <button type="button" onClick={() => onJump(index)}><i>✓</i>{step}</button>
            : <span><i>{done ? "✓" : index + 1}</i>{step}</span>}
        </li>;
      })}
    </ol>
    <div className="wizard-body" ref={heading} tabIndex={-1}>{children}</div>
  </section>;
}

export function StepHeading({ title, children }) {
  return <header className="step-heading"><h1>{title}</h1>{children && <p>{children}</p>}</header>;
}

export function Actions({ onBack, onNext, nextLabel = "Continue", busy }) {
  return <footer className="actions">
    {onBack ? <button type="button" className="button" onClick={onBack} disabled={busy}>Back</button> : <span />}
    {onNext && <button type="button" className="button button-primary" onClick={onNext} disabled={busy}>{nextLabel}</button>}
  </footer>;
}

let runningJobs = 0;
export const jobRunning = () => runningJobs > 0;

const warnBeforeLeaving = (event) => { event.preventDefault(); };

export function Working({ label, estimate }) {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    runningJobs += 1;
    window.addEventListener("beforeunload", warnBeforeLeaving);
    return () => {
      clearInterval(timer);
      runningJobs -= 1;
      window.removeEventListener("beforeunload", warnBeforeLeaving);
    };
  }, []);
  return <div className="working" role="status">
    <span className="spinner" aria-hidden="true" />
    <div>
      <strong>{label}</strong>
      <small>{elapsed}s elapsed{estimate ? ` · usually ${formatDuration(estimate)}` : ""}. Keep this page open.</small>
    </div>
  </div>;
}

const BLOCK_SIZES = [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768];
export const CIPHER_KEYS = ["n", "rounds", "layers_per_round", "shuffle_stride", "q"];

/** Edit the fields of VeinnParams. The server validates them, so its rules live in one place. */
export function CipherFields({ value, onChange }) {
  const set = (key) => (event) => onChange({ ...value, [key]: event.target.value });
  return <div className="grid">
    <Field label="Words per block (n)">
      <select value={value.n} onChange={(event) => onChange({ ...value, n: Number(event.target.value) })}>
        {BLOCK_SIZES.map((size) => <option key={size} value={size}>{size}</option>)}
      </select>
    </Field>
    <Field label="Rounds" type="number" min="1" max="256" value={value.rounds} onChange={set("rounds")} />
    <Field label="Layers per round" type="number" min="1" max="256" value={value.layers_per_round} onChange={set("layers_per_round")} />
    <Field label="Shuffle stride" type="number" min="1" value={value.shuffle_stride} onChange={set("shuffle_stride")} hint="Odd, and not 1 mod n" />
    <Field label="Prime modulus (q)" type="number" value={value.q} onChange={set("q")} hint="Prime, 1 mod 65536, at least 2^28" />
  </div>;
}

export function DropZone({ onFiles, label, hint, multiple = false }) {
  const [over, setOver] = useState(false);
  const input = useRef(null);
  return <div
    className={`dropzone ${over ? "dropzone-over" : ""}`}
    onDragOver={(event) => { event.preventDefault(); setOver(true); }}
    onDragLeave={() => setOver(false)}
    onDrop={(event) => { event.preventDefault(); setOver(false); if (event.dataTransfer.files.length) onFiles(event.dataTransfer.files); }}
  >
    <button type="button" className="button" onClick={() => input.current.click()}>{label}</button>
    <small>{hint || "or drop it here"}</small>
    <input ref={input} type="file" hidden multiple={multiple} aria-label={label}
      onChange={(event) => { if (event.target.files.length) onFiles(event.target.files); event.target.value = ""; }} />
  </div>;
}

/**
 * Pick a workspace file or add one from this computer.
 * `accepts` decides what can be selected, so a newly added file of the wrong kind is explained.
 */
export function FileChooser({ name, accepts, value, onChange, describe, empty, uploadLabel = "Choose a file", uploadHint, wrongKind, multiple = false, showIncomplete = false }) {
  const { files, upload } = useWorkspace();
  const [busy, setBusy] = useState(false);
  const [problems, setProblems] = useState([]);
  const choices = files.filter(accepts);
  const incomplete = showIncomplete ? files.filter((file) => file.type === "incomplete") : [];

  const add = async (fileList) => {
    setBusy(true);
    const { saved, errors, files: latest } = await upload(fileList);
    setBusy(false);
    const added = latest.filter((file) => saved.includes(file.name));
    const match = added.find(accepts);
    const stillMissing = latest.some((file) => file.type === "incomplete" && saved.includes(file.name));
    if (match) onChange(match.name);
    setProblems([...errors, ...(!match && added.length && !stillMissing && wrongKind ? [wrongKind] : [])]);
  };

  return <div className="chooser">
    {choices.length > 0
      ? <div className="file-options">{choices.map((file) => <Choice key={file.name} name={name} checked={value === file.name} onChange={() => onChange(file.name)}
          title={<code>{file.name}</code>} description={describe ? describe(file) : formatSize(file.size)} />)}</div>
      : empty && <p className="empty">{empty}</p>}
    {incomplete.map((file) => <Notice key={file.name} kind="warning" title={`${file.name} needs its partner file`}>
      Add <code>{file.missing}</code> as well. Encrypted files come in pairs, and both are needed to decrypt.
    </Notice>)}
    {busy ? <Working label="Adding to the workspace" /> : <DropZone onFiles={add} label={uploadLabel} hint={uploadHint} multiple={multiple} />}
    {problems.map((problem) => <Notice key={problem} kind="error">{problem}</Notice>)}
  </div>;
}

/** Choose a keystore, its passphrase and an entry. With allowNew, the entry can be a new name. */
export function KeystoreFields({ value, onChange, allowNew = false, newLabel, entryLabel = "Entry" }) {
  const { files } = useWorkspace();
  const keystores = files.filter((file) => file.type === "keystore");
  const selected = keystores.find((file) => file.name === value.keystore);
  // Merge into the latest state: the default below can land while the user is already typing
  const set = (change) => onChange((current) => ({ ...current, ...change }));

  useEffect(() => {
    if (!selected && keystores.length) set({ keystore: keystores[0].name, entry: "" });
  }, [selected, keystores.length]);

  if (!keystores.length) {
    return <p className="empty">No keystores yet. <a href="#/keys/keystore">Create a keystore</a> or add one on the <a href="#/files">Files</a> page.</p>;
  }
  const entries = selected?.entries || [];
  const creating = allowNew && (value.entry === "__new__" || !entries.length);
  return <div className="stack">
    {keystores.length > 1 && <Field label="Keystore">
      <select value={value.keystore} onChange={(event) => set({ keystore: event.target.value, entry: "" })}>
        {keystores.map((file) => <option key={file.name}>{file.name}</option>)}
      </select>
    </Field>}
    {keystores.length === 1 && <p className="muted-line">Keystore: <code>{keystores[0].name}</code></p>}
    <SecretField label="Passphrase" value={value.passphrase} onChange={(passphrase) => set({ passphrase })} />
    {entries.length > 0 && <Field label={entryLabel}>
      <select value={value.entry} onChange={(event) => set({ entry: event.target.value })}>
        <option value="" disabled>Choose…</option>
        {entries.map((entry) => <option key={entry}>{entry}</option>)}
        {allowNew && <option value="__new__">{newLabel}</option>}
      </select>
    </Field>}
    {!entries.length && !allowNew && <Notice kind="warning">This keystore is empty.</Notice>}
    {creating && <Field label={newLabel} value={value.newEntry || ""} onChange={(event) => set({ newEntry: event.target.value })}
      hint="VEINN generates a random secret and saves it under this name." />}
  </div>;
}

export const emptyKeystore = { keystore: "", passphrase: "", entry: "", newEntry: "" };

/** The fields a keystore-backed operation sends, or an explanation of what is missing. */
export function keystorePayload(value, entries = []) {
  const creating = value.entry === "__new__" || (!value.entry && !entries.length);
  const key_name = (creating ? value.newEntry : value.entry)?.trim();
  if (!value.keystore) return { problem: "Choose a keystore, or create one first." };
  if (!value.passphrase) return { problem: "Enter the keystore passphrase." };
  if (!key_name) return { problem: "Choose a keystore entry." };
  return { payload: { keystore: value.keystore, passphrase: value.passphrase, key_name } };
}

export function Summary({ rows }) {
  return <dl className="summary">
    {rows.filter(Boolean).map(({ label, value, onEdit }) => <div key={label}>
      <dt>{label}</dt>
      <dd>{value}</dd>
      {onEdit && <button type="button" className="link-button" onClick={onEdit} aria-label={`Edit ${label}`}>Edit</button>}
    </div>)}
  </dl>;
}
