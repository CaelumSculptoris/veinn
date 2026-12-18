import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { MAX_UPLOAD_BYTES, fetchFiles, uploadFile } from "./api.js";
import { formatSize } from "./lib.js";

const WorkspaceContext = createContext(null);
export const useWorkspace = () => useContext(WorkspaceContext);

export function WorkspaceProvider({ children }) {
  const [state, setState] = useState({ files: [], path: "", loaded: false, error: "" });

  const refresh = useCallback(async () => {
    try {
      const { files, workspace } = await fetchFiles();
      setState({ files, path: workspace, loaded: true, error: "" });
      return files;
    } catch (error) {
      setState((current) => ({ ...current, loaded: true, error: error.message }));
      return [];
    }
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  /** Upload browser files one at a time, so one failure does not lose the others. */
  const upload = useCallback(async (fileList) => {
    const saved = [];
    const errors = [];
    for (const file of Array.from(fileList)) {
      if (file.size > MAX_UPLOAD_BYTES) {
        errors.push(`${file.name} is ${formatSize(file.size)}. The limit is ${formatSize(MAX_UPLOAD_BYTES)}.`);
        continue;
      }
      try {
        saved.push(...(await uploadFile(file)).files);
      } catch (error) {
        errors.push(error.message);
      }
    }
    return { saved, errors, files: await refresh() };
  }, [refresh]);

  const value = useMemo(() => ({ ...state, refresh, upload }), [state, refresh, upload]);
  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>;
}
