import React, { useState } from "react";
import { downloadUrl, deleteFile, operate } from "../api.js";
import {
  Actions, Choice, CipherFields, CopyButton, Field, FileChooser, KeystoreFields, Notice, SecretField, Segments, StepHeading, Summary,
  Wizard, Working, emptyKeystore, keystorePayload,
} from "../components.jsx";
import { KEM_LABELS, blockCount, estimateSeconds, formatDuration, formatSize, generateSecret, uniqueName } from "../lib.js";
import { useWorkspace } from "../workspace.jsx";

const STEPS = ["Content", "Protection", "Settings", "Review"];
const STANDARD = { n: 2048, rounds: 2, layers_per_round: 2, shuffle_stride: 15, q: 2013265921 };
const QUICK = { ...STANDARD, n: 256 };
const CHAINING = {
  tweak: "Tweak (recommended): each block independent",
  cbc: "CBC",
  ctr: "CTR",
  cfb: "CFB",
  ecb: "ECB: no chaining, identical blocks stay identical",
};

export default function EncryptFlow({ presetKey, navigate }) {
  const { files, refresh } = useWorkspace();
  const [step, setStep] = useState(0);
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);

  const [source, setSource] = useState("text");
  const [message, setMessage] = useState("");
  const [inFile, setInFile] = useState("");

  const [method, setMethod] = useState(presetKey ? "public" : "seed");
  const [seedSource, setSeedSource] = useState("generate");
  const [generated, setGenerated] = useState(generateSecret);
  const [ownSeed, setOwnSeed] = useState("");
  const [keystore, setKeystore] = useState(emptyKeystore);
  const [pubfile, setPubfile] = useState(presetKey || "");

  const [preset, setPreset] = useState("standard");
  const [custom, setCustom] = useState(STANDARD);
  const [fileType, setFileType] = useState("json");
  const [mode, setMode] = useState("tweak");
  const [nonce, setNonce] = useState("");
  const [customName, setCustomName] = useState(null);
  const [security, setSecurity] = useState(null);

  const params = preset === "standard" ? STANDARD : preset === "quick" ? QUICK : custom;
  const inputBytes = source === "text"
    ? new TextEncoder().encode(message).length
    : files.find((file) => file.name === inFile)?.size || 0;
  const estimate = estimateSeconds(inputBytes, params);

  const taken = (name) => files.some((file) => file.name === `${name}.${fileType}` || file.name === `key_${name}.${fileType}`);
  const outName = customName ?? uniqueName(source === "text" ? "message.txt" : inFile || "encrypted", taken);
  const keystoreEntries = files.find((file) => file.name === keystore.keystore)?.entries || [];

  const go = (next) => { setProblem(""); setStep(next); };

  const seedPayload = () => {
    if (seedSource === "generate") return { payload: { seed: generated } };
    if (seedSource === "own") return ownSeed ? { payload: { seed: ownSeed } } : { problem: "Enter the shared secret." };
    return keystorePayload(keystore, keystoreEntries);
  };

  const checks = [
    () => {
      if (source === "text" && !message) return "Type a message to encrypt.";
      if (source === "file" && !inFile) return "Choose a file to encrypt.";
      return "";
    },
    () => {
      if (method === "public") return pubfile ? "" : "Choose the recipient's public key.";
      return seedPayload().problem || "";
    },
  ];

  const next = async () => {
    const issue = checks[step]?.() || "";
    setProblem(issue);
    if (issue) return;
    if (step === 2) {
      if (!outName.trim()) { setProblem("Give the output file a name."); return; }
      if (taken(outName)) { setProblem(`${outName}.${fileType} already exists. Choose another name.`); return; }
      setBusy(true);
      try {
        setSecurity((await operate("validate_options", { ...params, mode, nonce })).security);
      } catch (error) {
        setProblem(error.message);
        setBusy(false);
        return;
      }
      setBusy(false);
    }
    go(step + 1);
  };

  const encrypt = async () => {
    setBusy(true);
    setProblem("");
    const payload = {
      ...params, mode, nonce, file_type: fileType, out_file: outName,
      ...(source === "text" ? { message } : { in_path: inFile }),
      ...(method === "public" ? { pubfile } : seedPayload().payload),
    };
    try {
      setResult(await operate(method === "public" ? "encrypt_public" : "encrypt_veinn", payload));
      await refresh();
    } catch (error) {
      setProblem(error.message);
    } finally {
      setBusy(false);
    }
  };

  if (result) {
    return <Wizard title="Encrypt" steps={STEPS} current={step} complete>
      <EncryptResult result={result} method={method} inFile={source === "file" ? inFile : null}
        secret={method === "seed" && seedSource === "generate" ? generated : null}
        keystoreEntry={method === "seed" && seedSource === "keystore" ? keystorePayload(keystore, keystoreEntries).payload?.key_name : null}
        navigate={navigate} refresh={refresh} />
    </Wizard>;
  }

  const seedDescription = { generate: "New random secret", own: "A secret you provided", keystore: `From keystore ${keystore.keystore}` }[seedSource];
  const presetLabel = { standard: "Standard", quick: "Quick test", custom: "Custom" }[preset];

  return <Wizard title="Encrypt" steps={STEPS} current={step} onJump={go}>
    {step === 0 && <>
      <StepHeading title="What do you want to encrypt?" />
      <Segments label="Content type" value={source} onChange={(value) => { setSource(value); setProblem(""); }} options={[["text", "A message"], ["file", "A file"]]} />
      {source === "text"
        ? <Field label="Message" hint={message ? `${formatSize(inputBytes)}` : undefined}>
            <textarea rows={8} value={message} onChange={(event) => setMessage(event.target.value)} autoFocus />
          </Field>
        : <FileChooser name="input-file" value={inFile} onChange={setInFile} accepts={(file) => ["other", "public_key", "private_key"].includes(file.type)}
            uploadHint="or drop it here, up to 64 MB" />}
    </>}

    {step === 1 && <>
      <StepHeading title="Who should be able to open it?" />
      <div className="stack">
        <Choice name="method" checked={method === "seed"} onChange={() => setMethod("seed")} title="Anyone with a shared secret"
          description="You and the other person both hold the same secret. Share it with them over a separate, safe channel.">
          <div className="stack">
            <Segments label="Secret source" value={seedSource} onChange={setSeedSource} options={[["generate", "Generate one"], ["own", "Enter my own"], ["keystore", "Use a keystore"]]} />
            {seedSource === "generate" && <div className="secret-box">
              <code>{generated}</code>
              <div className="row">
                <CopyButton text={generated} />
                <button type="button" className="button button-quiet" onClick={() => setGenerated(generateSecret())}>New secret</button>
              </div>
            </div>}
            {seedSource === "own" && <SecretField label="Shared secret" value={ownSeed} onChange={setOwnSeed}
              hint={ownSeed && ownSeed.length < 16 ? "This secret is short and used directly as the key, so it could be guessed. Generated secrets are safer." : undefined} />}
            {seedSource === "keystore" && <KeystoreFields value={keystore} onChange={setKeystore} allowNew newLabel="New secret name" entryLabel="Saved secret" />}
          </div>
        </Choice>
        <Choice name="method" checked={method === "public"} onChange={() => setMethod("public")} title="Someone with a private key"
          description="Encrypt with their public key. Only their matching private key can open it, and no secret has to be shared.">
          <FileChooser name="public-key" value={pubfile} onChange={setPubfile} accepts={(file) => file.type === "public_key"}
            describe={(file) => KEM_LABELS[file.kem] || file.kem}
            empty={<>No public keys yet. Add the recipient's below, or <a href="#/keys/new">create a keypair</a> for yourself.</>}
            uploadLabel="Add a public key" wrongKind="That file isn't a VEINN public key." />
        </Choice>
      </div>
    </>}

    {step === 2 && <>
      <StepHeading title="Settings">The defaults suit most uses. Decryption reads these from the file, so the other person doesn't need them.</StepHeading>
      <div className="stack">
        <Field label="Save as" value={outName} onChange={(event) => setCustomName(event.target.value)}
          hint={<>Creates <code>{outName}.{fileType}</code> and <code>key_{outName}.{fileType}</code>. Both are needed to decrypt.</>} />
        <fieldset className="plain">
          <legend>Cipher strength</legend>
          <div className="stack">
            <Choice name="preset" checked={preset === "standard"} onChange={() => setPreset("standard")} title="Standard" badge="Recommended"
              description={`4 KB blocks, strong against known lattice attacks. This one takes ${formatDuration(estimateSeconds(inputBytes, STANDARD))}.`} />
            <Choice name="preset" checked={preset === "quick"} onChange={() => setPreset("quick")} title="Quick test"
              description={`Blocks too small for the lattice problem to be hard, for trying things out only. This one takes ${formatDuration(estimateSeconds(inputBytes, QUICK))}.`} />
            <Choice name="preset" checked={preset === "custom"} onChange={() => setPreset("custom")} title="Custom" description="Set each cipher parameter yourself.">
              <CipherFields value={custom} onChange={setCustom} />
            </Choice>
          </div>
        </fieldset>
        <details className="advanced">
          <summary>Advanced options</summary>
          <div className="stack">
            <Field label="File format">
              <select value={fileType} onChange={(event) => setFileType(event.target.value)}>
                <option value="json">JSON: readable text</option>
                <option value="bin">Binary: smaller</option>
              </select>
            </Field>
            <Field label="Chaining mode">
              <select value={mode} onChange={(event) => setMode(event.target.value)}>
                {Object.entries(CHAINING).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
              </select>
            </Field>
            <Field label="Custom nonce" value={nonce} onChange={(event) => setNonce(event.target.value)}
              hint="Base64, at least 16 bytes. Leave blank for a random one: reusing a nonce weakens encryption." />
          </div>
        </details>
        {mode === "ecb" && <Notice kind="warning" title="ECB reveals patterns">Identical blocks encrypt identically. Use it only to study the cipher.</Notice>}
      </div>
    </>}

    {step === 3 && <>
      <StepHeading title="Ready to encrypt?" />
      <Summary rows={[
        { label: "Content", value: source === "text" ? `Message, ${formatSize(inputBytes)}` : <><code>{inFile}</code>, {formatSize(inputBytes)}</>, onEdit: () => go(0) },
        { label: "Protection", value: method === "public" ? <>Public key <code>{pubfile}</code></> : seedDescription, onEdit: () => go(1) },
        { label: "Strength", value: `${presetLabel}: n=${params.n}, ${params.rounds} rounds, ${params.layers_per_round} layers`, onEdit: () => go(2) },
        { label: "Chaining", value: mode.toUpperCase(), onEdit: () => go(2) },
        security && { label: "Security", value: `Lattice attacks need about 2^${security.classical} operations (2^${security.quantum} quantum). The ${security.classical > security.capped ? "256-bit key sets the limit" : "lattice sets the limit"}.` },
        { label: "Output", value: <code>{outName}.{fileType}</code>, onEdit: () => go(2) },
        { label: "Size", value: `${blockCount(inputBytes, params.n)} block${blockCount(inputBytes, params.n) === 1 ? "" : "s"}, ${formatDuration(estimate)}` },
      ]} />
      {security && !security.recommended && <Notice kind="warning" title="Don't use these settings to protect anything">
        At n = {params.n} the lattice problem behind the cipher is too small to be hard. Use at least n = 1024.
      </Notice>}
      {estimate > 300 && !busy && <Notice kind="warning" title={`This will take ${formatDuration(estimate)}`}>
        The cipher processes each block in Python, and the job can't be stopped once it starts. Keep this page open.
      </Notice>}
      {busy && <Working label="Encrypting" estimate={estimate} />}
    </>}

    {problem && <Notice kind="error">{problem}</Notice>}
    <Actions onBack={step > 0 ? () => go(step - 1) : null} busy={busy}
      onNext={step === 3 ? encrypt : next} nextLabel={step === 3 ? "Encrypt" : "Continue"} />
  </Wizard>;
}

function EncryptResult({ result, method, inFile, secret, keystoreEntry, navigate, refresh }) {
  const [removed, setRemoved] = useState(false);
  const [problem, setProblem] = useState("");
  const removeOriginal = async () => {
    try {
      await deleteFile(inFile);
      setRemoved(true);
      await refresh();
    } catch (error) {
      setProblem(error.message);
    }
  };
  return <>
    <StepHeading title="Encrypted">Send the recipient the bundle, which holds both files.</StepHeading>
    <div className="result-downloads">
      <a className="button button-primary" href={downloadUrl(result.output, { bundle: true })}>Download bundle (.zip)</a>
      <small>Or download <a href={downloadUrl(result.output)}>{result.output}</a> and <a href={downloadUrl(result.sidecar)}>{result.sidecar}</a> separately. Both are needed to decrypt.</small>
    </div>
    {secret && <Notice kind="warning" title="Save this secret now">
      <p>It isn't stored anywhere, and the file can't be opened without it.</p>
      <div className="secret-box"><code>{secret}</code><CopyButton text={secret} /></div>
    </Notice>}
    {keystoreEntry && <Notice>The secret is saved in your keystore as <code>{keystoreEntry}</code>.</Notice>}
    {method === "seed" && !secret && !keystoreEntry && <Notice>The other person will need the secret you entered.</Notice>}
    <Notice title="Decrypt it soon, or allow an older file">
      By default, VEINN rejects files more than an hour old to block replayed messages. Whoever decrypts later can allow an older file in the decrypt wizard.
    </Notice>
    {inFile && !removed && <Notice title="The original is still in the workspace">
      <p><code>{inFile}</code> is not encrypted.</p>
      <button type="button" className="button" onClick={removeOriginal}>Delete the original</button>
    </Notice>}
    {removed && <Notice><code>{inFile}</code> was deleted from the workspace.</Notice>}
    {problem && <Notice kind="error">{problem}</Notice>}
    <footer className="actions">
      <button type="button" className="button" onClick={() => navigate(`/decrypt?file=${encodeURIComponent(result.output)}`)}>Test by decrypting</button>
      <button type="button" className="button" onClick={() => navigate("/")}>Done</button>
    </footer>
  </>;
}
