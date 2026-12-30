import {loadPyodide} from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";

async function check() {
  const py = await loadPyodide();
  postMessage({stage: "Loading scikit-learn and its dependencies…"});
  await py.loadPackage(["micropip", "scikit-learn"]);
  postMessage({stage: "Installing target-encoding 2.0.0 from PyPI…"});
  await py.runPythonAsync(`
import micropip
await micropip.install("target-encoding==2.0.0")
`);
  const source = await fetch("./flip.py");
  if (!source.ok) throw new Error("Cannot fetch flip.py");
  py.FS.writeFile("flip.py", await source.text(), {encoding: "utf8"});
  postMessage({stage: "Running all 24 cases in this browser…"});
  const result = py.runPython(`
from flip import experiment
import json
json.dumps(experiment())
`);
  postMessage({version: py.version, result: JSON.parse(result)});
}

check().catch(error => postMessage({error: String(error)}));
