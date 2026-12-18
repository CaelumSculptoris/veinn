export const MAX_UPLOAD_BYTES = 64 * 1024 * 1024;

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch {
    throw new Error("Can't reach the VEINN server. Check that it is still running, then try again.");
  }
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(body.error || "The request failed.");
    error.code = body.code;
    throw error;
  }
  return body;
}

export const operate = (operation, payload = {}) => request("/api/operate", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ ...payload, operation }),
});

export const fetchFiles = () => request("/api/files");
export const selfTest = () => request("/api/self-test");

const named = (path, name) => `${path}?name=${encodeURIComponent(name)}`;

export const uploadFile = (file) => request(named("/api/files", file.name), { method: "POST", body: file });
export const deleteFile = (name) => request(named("/api/files", name), { method: "DELETE" });
export const downloadUrl = (name, { bundle = false } = {}) => `${named("/api/files/download", name)}${bundle ? "&bundle=1" : ""}`;
