import React, { useState } from "react";
import { downloadUrl, operate } from "../api.js";
import { Actions, Choice, Field, Notice, SecretField, StepHeading, Wizard, Working } from "../components.jsx";
import { KEM_LABELS, uniqueName } from "../lib.js";
import { useWorkspace } from "../workspace.jsx";

const RING_SIZES = [32, 64, 128, 256, 512, 1024, 2048, 4096];
const RECOMMENDED_RING = 2048;

function typeLabel(file) {
  if (file.type === "keystore") return `${file.entries.length} ${file.entries.length === 1 ? "entry" : "entries"}${file.entries.length ? `: ${file.entries.join(", ")}` : ""}`;
  return `${file.type === "public_key" ? "Public" : "Private"} · ${KEM_LABELS[file.kem] || file.kem}`;
}

export function KeysHome({ navigate }) {
  const { files } = useWorkspace();
  const keys = files.filter((file) => ["public_key", "private_key", "keystore"].includes(file.type));
  return <section className="page">
    <header className="step-heading"><h1>Keys</h1><p>A keypair lets people encrypt to you without sharing a secret. A keystore protects private keys and saved secrets with a passphrase.</p></header>
    <div className="task-grid task-grid-two">
      <a className="task" href="#/keys/new"><strong>Create a keypair</strong><span>Share the public key. Keep the private key to decrypt.</span></a>
      <a className="task" href="#/keys/keystore"><strong>Create a keystore</strong><span>One passphrase-protected place for keys and secrets.</span></a>
    </div>
    <h2>In this workspace</h2>
    {keys.length === 0
      ? <p className="empty">No keys or keystores yet.</p>
      : <ul className="file-list">{keys.map((file) => <li key={file.name}>
          <div className="file-main"><code>{file.name}</code><small>{typeLabel(file)}</small></div>
          <div className="row">
            {file.type === "public_key" && <button type="button" className="button button-quiet" onClick={() => navigate(`/encrypt?key=${encodeURIComponent(file.name)}`)}>Encrypt with this</button>}
            <a className="button button-quiet" href={downloadUrl(file.name)}>Download</a>
          </div>
        </li>)}</ul>}
  </section>;
}

export function KeypairFlow({ navigate }) {
  const { files, refresh } = useWorkspace();
  const keystores = files.filter((file) => file.type === "keystore");
  const taken = (name) => files.some((file) => file.name === name);
  const [step, setStep] = useState(0);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);

  const [name, setName] = useState("my-key");
  const [kem, setKem] = useState("kyber");
  const [ringSize, setRingSize] = useState(RECOMMENDED_RING);
  const [modulus, setModulus] = useState(2013265921);

  const [storage, setStorage] = useState("keystore");
  const [existing, setExisting] = useState("");
  const [newKeystore, setNewKeystore] = useState("keystore.json");
  const [passphrase, setPassphrase] = useState("");
  const [confirmation, setConfirmation] = useState("");

  const chosenKeystore = existing || keystores[0]?.name || "__new__";
  const creatingKeystore = chosenKeystore === "__new__";
  const baseName = name.trim();
  const pubfile = `${baseName}_public.json`;
  const privfile = `${baseName}_private.json`;
  const STEPS = ["Key type", "Private key", "Done"];

  const toStorage = () => {
    if (!baseName) { setProblem("Give the keypair a name."); return; }
    if (taken(pubfile)) { setProblem(`${pubfile} already exists. Choose another name.`); return; }
    setProblem("");
    setStep(1);
  };

  const create = async () => {
    const storeInKeystore = storage === "keystore";
    const keystoreName = creatingKeystore ? newKeystore.trim() : chosenKeystore;
    const entries = keystores.find((file) => file.name === chosenKeystore)?.entries || [];
    const issue = storeInKeystore
      ? (!passphrase && "Enter the keystore passphrase.")
        || (creatingKeystore && !keystoreName && "Name the new keystore.")
        || (creatingKeystore && taken(keystoreName) && `${keystoreName} already exists. Choose another name.`)
        || (creatingKeystore && passphrase !== confirmation && "The passphrases don't match.")
        || (!creatingKeystore && entries.includes(baseName) && `This keystore already has an entry named ${baseName}. Go back and choose another name.`)
      : taken(privfile) && `${privfile} already exists. Go back and choose another name.`;
    setProblem(issue || "");
    if (issue) return;

    setBusy(true);
    try {
      const body = await operate("generate_keypair", {
        kem, pubfile,
        ...(kem === "veinn" ? { n: ringSize, q: modulus } : {}),
        ...(storeInKeystore
          ? { keystore: keystoreName, new_keystore: creatingKeystore, passphrase, key_name: baseName }
          : { privfile }),
      });
      setResult({ ...body, keystore: storeInKeystore ? keystoreName : null, privfile: storeInKeystore ? null : privfile });
      setStep(2);
      await refresh();
    } catch (error) {
      setProblem(error.message);
    } finally {
      setBusy(false);
    }
  };

  return <Wizard title="Create a keypair" steps={STEPS} current={step} onJump={(index) => { setProblem(""); setStep(index); }} complete={Boolean(result)}>
    {step === 0 && <>
      <StepHeading title="What kind of keypair?" />
      <div className="stack">
        <Field label="Name" value={name} onChange={(event) => setName(event.target.value)} autoFocus
          hint={baseName ? <>The public key is saved as <code>{pubfile}</code>.</> : undefined} />
        <Choice name="kem" checked={kem === "kyber"} onChange={() => setKem("kyber")} title="Kyber (ML-KEM-768)" badge="Recommended"
          description="The NIST post-quantum standard. Its parameters are fixed." />
        <Choice name="kem" checked={kem === "veinn"} onChange={() => setKem("veinn")} title="VEINN Ring-LWE"
          description="This project's experimental KEM, for research.">
          <div className="grid">
            <Field label="Ring dimension (n)">
              <select value={ringSize} onChange={(event) => setRingSize(Number(event.target.value))}>
                {RING_SIZES.map((size) => <option key={size} value={size}>{size}</option>)}
              </select>
            </Field>
            <Field label="Prime modulus (q)" type="number" value={modulus} onChange={(event) => setModulus(event.target.value)} />
          </div>
          {ringSize < RECOMMENDED_RING && <Notice kind="warning">Below n = {RECOMMENDED_RING}, this KEM may not reach 128-bit Ring-LWE security.</Notice>}
        </Choice>
      </div>
      {problem && <Notice kind="error">{problem}</Notice>}
      <Actions onNext={toStorage} />
    </>}

    {step === 1 && <>
      <StepHeading title="Where should the private key go?">Anyone with this key can read messages encrypted to you.</StepHeading>
      <div className="stack">
        <Choice name="storage" checked={storage === "keystore"} onChange={() => setStorage("keystore")} title="In a keystore" badge="Recommended"
          description="Encrypted with a passphrase.">
          <div className="stack">
            <Field label="Keystore">
              <select value={chosenKeystore} onChange={(event) => { setExisting(event.target.value); setPassphrase(""); setConfirmation(""); }}>
                {keystores.map((file) => <option key={file.name}>{file.name}</option>)}
                <option value="__new__">Create a new keystore</option>
              </select>
            </Field>
            {creatingKeystore && <Field label="New keystore name" value={newKeystore} onChange={(event) => setNewKeystore(event.target.value)} />}
            <SecretField label={creatingKeystore ? "Choose a passphrase" : "Passphrase"} value={passphrase} onChange={setPassphrase} autoComplete="new-password"
              hint={creatingKeystore ? "It can't be recovered if you lose it." : undefined} />
            {creatingKeystore && <SecretField label="Confirm passphrase" value={confirmation} onChange={setConfirmation} autoComplete="new-password" />}
          </div>
        </Choice>
        <Choice name="storage" checked={storage === "file"} onChange={() => setStorage("file")} title="In a plain file"
          description={<>Saved unencrypted as <code>{privfile}</code>. Convenient for testing, but anyone who can read it can decrypt your files.</>} />
        {busy && <Working label="Creating the keypair" />}
        {problem && <Notice kind="error">{problem}</Notice>}
      </div>
      <Actions onBack={() => { setProblem(""); setStep(0); }} onNext={create} nextLabel="Create keypair" busy={busy} />
    </>}

    {step === 2 && result && <>
      <StepHeading title="Keypair created">Give the public key to anyone who should be able to encrypt files for you.</StepHeading>
      <div className="row">
        <a className="button button-primary" href={downloadUrl(result.public_key)}>Download public key</a>
        <button type="button" className="button" onClick={() => navigate(`/encrypt?key=${encodeURIComponent(result.public_key)}`)}>Encrypt with this key</button>
      </div>
      {result.keystore
        ? <Notice title="Your private key is safe in the keystore">Saved in <code>{result.keystore}</code> as <code>{baseName}</code>. You'll need the passphrase to decrypt.</Notice>
        : <Notice kind="warning" title="Your private key isn't encrypted">
            <p>Keep <code>{result.privfile}</code> private. Back it up if you need to decrypt later.</p>
            <a className="button" href={downloadUrl(result.privfile)}>Download private key</a>
          </Notice>}
      <footer className="actions"><span /><button type="button" className="button" onClick={() => navigate("/keys")}>Done</button></footer>
    </>}
  </Wizard>;
}

export function KeystoreFlow({ navigate }) {
  const { files, refresh } = useWorkspace();
  const taken = (name) => files.some((file) => file.name === name);
  const [name, setName] = useState(null);
  const [passphrase, setPassphrase] = useState("");
  const [confirmation, setConfirmation] = useState("");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [created, setCreated] = useState("");
  const keystoreName = name ?? uniqueName("keystore.json", taken);

  const create = async () => {
    const issue = (!keystoreName.trim() && "Name the keystore.")
      || (taken(keystoreName.trim()) && `${keystoreName.trim()} already exists. Choose another name.`)
      || (!passphrase && "Choose a passphrase.")
      || (passphrase !== confirmation && "The passphrases don't match.")
      || "";
    setProblem(issue);
    if (issue) return;
    setBusy(true);
    try {
      const { output } = await operate("create_keystore", { keystore: keystoreName.trim(), passphrase });
      setCreated(output);
      await refresh();
    } catch (error) {
      setProblem(error.message);
    } finally {
      setBusy(false);
    }
  };

  if (created) {
    return <section className="page">
      <StepHeading title="Keystore created"><code>{created}</code> is ready, and you can choose it when you create a keypair or save a secret.</StepHeading>
      <footer className="actions">
        <a className="button" href="#/keys/new">Create a keypair</a>
        <button type="button" className="button" onClick={() => navigate("/keys")}>Done</button>
      </footer>
    </section>;
  }
  return <section className="page page-narrow">
    <StepHeading title="Create a keystore">One passphrase protects everything you store in it.</StepHeading>
    <div className="stack">
      <Field label="Name" value={keystoreName} onChange={(event) => setName(event.target.value)} />
      <SecretField label="Passphrase" value={passphrase} onChange={setPassphrase} autoComplete="new-password" hint="It can't be recovered if you lose it." />
      <SecretField label="Confirm passphrase" value={confirmation} onChange={setConfirmation} autoComplete="new-password" />
      {busy && <Working label="Creating the keystore" />}
      {problem && <Notice kind="error">{problem}</Notice>}
    </div>
    <Actions onBack={() => navigate("/keys")} onNext={create} nextLabel="Create keystore" busy={busy} />
  </section>;
}
