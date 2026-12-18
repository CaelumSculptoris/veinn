// Words per block * 2 bytes per word; ISO 7816 padding always adds at least one byte.
export const blockCount = (bytes, n) => Math.floor(bytes / (2 * n)) + 1;

// Measured at the defaults, about 1.1 ms per block; block cost scales with n log n * rounds * layers.
// Format 1 files use the older, far slower cipher. A seed also costs about 0.2 s to stretch.
export function estimateSeconds(bytes, { n, rounds, layers_per_round: layers }, format = 2) {
  const work = Number(n) * Math.log2(Number(n)) * Number(rounds) * Number(layers);
  const blocks = blockCount(bytes, Number(n));
  if (format === 1) return (work / (2048 * 11 * 15 * 15)) * (12 + 5.6 * blocks);
  return 0.2 + (work / (2048 * 11 * 2 * 2)) * 0.0011 * blocks;
}

export function formatDuration(seconds) {
  if (seconds < 2) return "under 2 seconds";
  if (seconds < 90) return `about ${Math.round(seconds)} seconds`;
  if (seconds < 5400) return `about ${Math.round(seconds / 60)} minutes`;
  return `about ${Math.round(seconds / 3600)} hours`;
}

export function formatSize(bytes) {
  if (bytes < 1024) return `${bytes} bytes`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function formatAge(timestamp) {
  const seconds = Date.now() / 1000 - timestamp;
  if (seconds < -60) return "dated in the future";
  if (seconds < 60) return "just now";
  const units = [["year", 31536000], ["day", 86400], ["hour", 3600], ["minute", 60]];
  const [unit, size] = units.find(([, length]) => seconds >= length);
  const count = Math.floor(seconds / size);
  return `${count} ${unit}${count === 1 ? "" : "s"} ago`;
}

// The same strength as secrets.token_urlsafe(48), which the CLI uses for new seeds.
export function generateSecret() {
  const bytes = crypto.getRandomValues(new Uint8Array(48));
  return btoa(String.fromCharCode(...bytes)).replaceAll("+", "-").replaceAll("/", "_").replaceAll("=", "");
}

/** Add -2, -3, ... before the extension until isTaken says the name is free. */
export function uniqueName(name, isTaken) {
  if (!isTaken(name)) return name;
  const dot = name.lastIndexOf(".");
  const [stem, extension] = dot > 0 ? [name.slice(0, dot), name.slice(dot)] : [name, ""];
  for (let suffix = 2; ; suffix += 1) {
    const candidate = `${stem}-${suffix}${extension}`;
    if (!isTaken(candidate)) return candidate;
  }
}

export const KEM_LABELS = { kyber: "Kyber (ML-KEM-768)", veinn: "VEINN Ring-LWE" };
