import React, { useEffect, useState } from "react";
import { deleteFile, downloadUrl, operate } from "../api.js";
import {
  Actions, CIPHER_KEYS, CipherFields, CopyButton, Field, FileChooser, KeystoreFields, Notice, SecretField, Segments, StepHeading,
  Wizard, Working, emptyKeystore, keystorePayload,
} from "../components.jsx";
import { KEM_LABELS, estimateSeconds, formatAge, formatSize, uniqueName } from "../lib.js";
import { useWorkspace } from "../workspace.jsx";

const STEPS = ["File", "Unlock", "Result"];
const DEFAULT_AGE = 3600;
const AGES = [[3600, "1 hour"], [86400, "1 day"], [604800, "1 week"], [2592000, "30 days"], [31536000, "1 year"], [315360000, "10 years"]];

const fileAge = (ciphertext) => Math.abs(Date.now() / 1000 - ciphertext.encrypted_at);

export default function DecryptFlow({ presetFile, navigate }) {
  const { files, loaded, refresh } = useWorkspace();
  const [step, setStep] = useState(presetFile ? 1 : 0);
  const [selected, setSelected] = useState(presetFile || "");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState(null);

  const [seedSource, setSeedSource] = useState("typed");
  const [seed, setSeed] = useState("");
  const [keySource, setKeySource] = useState("file");
  const [privfile, setPrivfile] = useState("");
  const [keystore, setKeystore] = useState(emptyKeystore);
  const [maxAge, setMaxAge] = useState(DEFAULT_AGE);
  const [customName, setCustomName] = useState(null);
  const [override, setOverride] = useState(null);

  const file = files.find((candidate) => candidate.name === selected && candidate.type === "ciphertext");
  const info = file?.ciphertext;
  const isSeed = info?.method === "seed";
  const keystoreEntries = files.find((candidate) => candidate.name === keystore.keystore)?.entries || [];
  const taken = (name) => files.some((candidate) => candidate.name === name);
  const outName = customName ?? (selected ? uniqueName(selected.replace(/\.(json|bin)$/, ""), taken) : "");
  const tooOld = info && fileAge(info) > maxAge;
  const cipherValues = override ?? info?.params;
  const settingsChanged = Boolean(info && override) && CIPHER_KEYS.some((key) => String(override[key]) !== String(info.params[key]));
  const usesKeystore = isSeed ? seedSource === "keystore" : keySource === "keystore";

  // A preset file comes from a link, so it may no longer exist once files have loaded
  useEffect(() => {
    if (step === 1 && !file && loaded) setStep(0);
  }, [step, file, loaded]);

  const go = (next) => { setProblem(""); setStep(next); };

  const toUnlock = () => {
    if (!file) { setProblem("Choose an encrypted file."); return; }
    go(1);
  };

  const decrypt = async () => {
    const keystoreLogin = usesKeystore ? keystorePayload(keystore, keystoreEntries) : {};
    const issue = keystoreLogin.problem
      || (!usesKeystore && isSeed && !seed && "Enter the shared secret.")
      || (!usesKeystore && !isSeed && !privfile && "Choose a private key.")
      || (!outName.trim() && "Give the decrypted file a name.")
      || (taken(outName) && `${outName} already exists. Choose another name.`)
      || (tooOld && "This file is older than the allowed age. Choose a longer one above, or stop if you weren't expecting an old file.")
      || "";
    setProblem(issue);
    if (issue) return;

    setBusy(true);
    const key = usesKeystore ? keystoreLogin.payload : isSeed ? { seed } : { privfile };
    try {
      const body = await operate(isSeed ? "decrypt_veinn" : "decrypt_private", {
        enc_file: selected, out_path: outName, validity_window: maxAge, ...key,
        ...(settingsChanged ? { params_override: override } : {}),
      });
      setResult(body);
      setStep(2);
      await refresh();
    } catch (error) {
      setProblem(error.message);
    } finally {
      setBusy(false);
    }
  };

  return <Wizard title="Decrypt" steps={STEPS} current={step} onJump={go} complete={Boolean(result)}>
    {step === 0 && <>
      <StepHeading title="Which file do you want to decrypt?">Add the bundle you received, or both of its files. VEINN works out what's needed to open it.</StepHeading>
      <FileChooser name="encrypted-file" value={selected} onChange={(name) => { setSelected(name); setCustomName(null); setOverride(null); }}
        accepts={(candidate) => candidate.type === "ciphertext"}
        describe={(candidate) => `Encrypted ${formatAge(candidate.ciphertext.encrypted_at)} · ${candidate.ciphertext.method === "seed" ? "needs the shared secret" : "needs a private key"}`}
        empty="No encrypted files in the workspace yet."
        uploadLabel="Add encrypted files" uploadHint="the .zip bundle, or both files, up to 64 MB each" multiple showIncomplete
        wrongKind="That doesn't look like a VEINN encrypted file. Add the .zip bundle, or both the file and its key_ partner." />
      {problem && <Notice kind="error">{problem}</Notice>}
      <Actions onNext={toUnlock} />
    </>}

    {step === 1 && file && <>
      <StepHeading title={isSeed ? "Enter the shared secret" : "Choose the private key"}>
        <code>{selected}</code> was encrypted {formatAge(info.encrypted_at)}{isSeed ? " with a shared secret" : ` for a ${KEM_LABELS[info.kem] || info.kem} key`}.
      </StepHeading>
      <div className="stack">
        {isSeed
          ? <>
              <Segments label="Secret source" value={seedSource} onChange={setSeedSource} options={[["typed", "Enter it"], ["keystore", "Use a keystore"]]} />
              {seedSource === "typed"
                ? <SecretField label="Shared secret" value={seed} onChange={setSeed} />
                : <KeystoreFields value={keystore} onChange={setKeystore} entryLabel="Saved secret" />}
            </>
          : <>
              <Segments label="Private key source" value={keySource} onChange={setKeySource} options={[["file", "Key file"], ["keystore", "Keystore"]]} />
              {keySource === "file"
                ? <FileChooser name="private-key" value={privfile} onChange={setPrivfile}
                    accepts={(candidate) => candidate.type === "private_key" && candidate.kem === info.kem}
                    describe={(candidate) => KEM_LABELS[candidate.kem] || candidate.kem}
                    empty={`No ${KEM_LABELS[info.kem] || info.kem} private key files in the workspace.`}
                    uploadLabel="Add a private key" wrongKind={`That file isn't a ${KEM_LABELS[info.kem] || info.kem} private key.`} />
                : <KeystoreFields value={keystore} onChange={setKeystore} entryLabel="Key" />}
            </>}

        {tooOld && <Notice kind="warning" title={`This file was encrypted ${formatAge(info.encrypted_at)}`}>
          VEINN rejects files older than the allowed age, so an attacker can't resend an old message. Only allow it if you were expecting this file.
        </Notice>}
        <Field label="Allowed age">
          <select value={maxAge} onChange={(event) => setMaxAge(Number(event.target.value))}>
            {AGES.map(([seconds, label]) => <option key={seconds} value={seconds}>{label}</option>)}
          </select>
        </Field>
        <Field label="Save decrypted file as" value={outName} onChange={(event) => setCustomName(event.target.value)} />
        {info.format === 1 && <Notice title="This file uses VEINN's older cipher">It can still be decrypted, but it may take much longer. Encrypting it again would use the lattice cipher.</Notice>}
        <details className="advanced" open={settingsChanged || undefined}>
          <summary>Cipher settings</summary>
          <div className="stack">
            <p className="muted-line">Filled in from the file, with {info.chaining_mode.toUpperCase()} chaining. This file only decrypts correctly with these values, so change them only to experiment.</p>
            <CipherFields value={cipherValues} onChange={setOverride} />
            {settingsChanged && <Notice kind="warning" title="These differ from the file's settings">
              <p>Decryption will probably fail. If it does produce output, nothing can confirm that the output is correct.</p>
              <button type="button" className="button" onClick={() => setOverride(null)}>Reset to the file's settings</button>
            </Notice>}
          </div>
        </details>
        {busy && <Working label="Decrypting" estimate={estimateSeconds(file.size / (info.format === 1 ? 6 : info.file_type === "bin" ? 1 : 3), cipherValues, info.format)} />}
        {problem && <Notice kind="error">{problem}</Notice>}
      </div>
      <Actions onBack={() => go(0)} onNext={decrypt} nextLabel="Decrypt" busy={busy} />
    </>}

    {step === 2 && result && <DecryptResult result={result} navigate={navigate} refresh={refresh} />}
  </Wizard>;
}

function DecryptResult({ result, navigate, refresh }) {
  const [removed, setRemoved] = useState(false);
  const [problem, setProblem] = useState("");
  const remove = async () => {
    try {
      await deleteFile(result.output);
      setRemoved(true);
      await refresh();
    } catch (error) {
      setProblem(error.message);
    }
  };
  return <>
    {result.settings_overridden
      ? <>
          <StepHeading title="Decrypted, but not verified" />
          <Notice kind="warning" title="This output may be wrong">
            The authenticity check covers the file's own settings, and you changed them. The result could be meaningless.
          </Notice>
        </>
      : <StepHeading title="Decrypted">The file passed its authenticity check.</StepHeading>}
    {result.is_text
      ? <div className="plaintext">
          <div className="row row-between"><strong>Message</strong><CopyButton text={result.preview} /></div>
          <pre tabIndex={0}>{result.preview}</pre>
          {result.truncated && <small>Showing the start only. Download the file to see all of it.</small>}
        </div>
      : <Notice title="This is a binary file">It can't be shown here, but you can download it. It's {formatSize(result.size)}.</Notice>}
    {!removed
      ? <div className="row">
          <a className="button button-primary" href={downloadUrl(result.output)}>Download {result.output}</a>
          <button type="button" className="button" onClick={remove}>Delete the decrypted copy</button>
        </div>
      : <Notice><code>{result.output}</code> was deleted from the workspace.</Notice>}
    {!removed && <small className="muted-line">An unencrypted copy stays in the workspace until you delete it.</small>}
    {problem && <Notice kind="error">{problem}</Notice>}
    <footer className="actions"><span /><button type="button" className="button" onClick={() => navigate("/")}>Done</button></footer>
  </>;
}
