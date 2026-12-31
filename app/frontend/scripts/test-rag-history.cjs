const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");
for (const extension of [".ts", ".tsx"]) require.extensions[extension] = (module, filename) => module._compile(ts.transpileModule(fs.readFileSync(filename, "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX }
}).outputText, filename);
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const { default: Drawer, getHistoryModelLabel } = require("../app/components/ScanHistoryDrawer.tsx");
const Assistant = require("../app/components/ClinicalRagAssistant.tsx").default;
const history = require("../app/lib/scanHistoryDb.ts");

function record(id, overrides = {}) {
  return { id, filename: `${id}.png`, fileBlob: new Blob(["deidentified image"]), mimeType: "image/png", createdAt: 1,
    analyzedAt: "12/12/2026 10:00", summaryLabel: "Reference only", prediction: { active_model: "standard" },
    previewUrl: "blob:fixture", signedOffAt: "12/12/2026 10:01", ...overrides };
}

test("History preserves actual model identity, including legacy and unavailable specialists", () => {
  for (const [id, expected] of [["standard", "Standard CADx"], ["convnext_tiny", "ConvNeXt-Tiny 512"], ["ag_mtcnet", "AG-MTCNet"], ["resnet50", "ResNet-50"], ["wsol", "WSOL Specialist"], ["external_v9", "external_v9"]]) {
    assert.equal(getHistoryModelLabel(record("scan", { modelName: id, prediction: { active_model: id } })), expected);
  }
  assert.equal(getHistoryModelLabel(record("scan", { modelName: "convnext_tiny", prediction: { active_model: "convnext_tiny", model_display_name: "AG-ConvNeXt-Tiny 512" } })), "AG-ConvNeXt-Tiny 512");
  assert.equal(getHistoryModelLabel(record("scan", { prediction: {} })), "Unknown model");
  assert.equal(getHistoryModelLabel(record("scan", { modelName: "standard", prediction: { active_model: "resnet50" } })), "ResNet-50");
  assert.equal(getHistoryModelLabel(record("scan", { modelName: {}, prediction: { active_model: null, model_display_name: {} } })), "Unknown model");
});

test("History drawer is a labeled modal and only marks a matching revision as reviewed", () => {
  const html = renderToStaticMarkup(React.createElement(Drawer, { isOpen: true, onClose() {}, onSelect() {}, onClear() {}, onDeleteItem() {}, activeId: null,
    items: [record("legacy"), record("valid", { reportRevision: 2, signedRevision: 2 }), record("changed", { reportRevision: 3, signedRevision: 2 })] }));
  assert.match(html, /role="dialog"/); assert.match(html, /aria-modal="true"/);
  assert.equal((html.match(/Demo reviewed/g) || []).length, 1);
  assert.equal((html.match(/data-testid="history-model-badge"/g) || []).length, 3);
  assert.match(html, /deidentified samples only/);
  assert.doesNotMatch(html, /Zero server retention/);
});

test("Accepted cases retain educational retrieval while the automated report is withheld", () => {
  const prediction = { safety: { is_safe: true, decision: "ACCEPT" }, report: { is_blocked: true, active_findings: [] } };
  const html = renderToStaticMarkup(React.createElement(Assistant, { prediction, ratio: .23 }));
  assert.match(html, /Clinical inquiry/); assert.match(html, /automated impression is withheld/);
  assert.match(html, /Reference retrieval does not confirm a diagnosis/);
  assert.doesNotMatch(html, /Case references are locked/);
});

test("RAG rejects unknown safety and unavailable inference without claiming verification", () => {
  for (const prediction of [{}, { safety: { is_safe: true } }, { safety: { is_safe: false, decision: "REJECT" } }, { safety: { is_safe: true, decision: "ACCEPT" }, inference_source: "unavailable" }]) {
    const html = renderToStaticMarkup(React.createElement(Assistant, { prediction, ratio: null }));
    assert.match(html, /Case references are locked/); assert.doesNotMatch(html, /<form/);
    assert.doesNotMatch(html, /Radiograph flagged as OOD/);
    assert.doesNotMatch(html, /Citation Verified/);
  }
});

test("IndexedDB rehydration invalidates legacy or stale sign-off without deleting its record", async () => {
  const rows = [record("legacy"), record("current", { reportRevision: 4, signedRevision: 4 }), record("stale", { reportRevision: 5, signedRevision: 4 }), record("invalid", { reportRevision: -1, signedRevision: -1 })];
  const previous = global.window;
  global.window = { indexedDB: { open() {
    const request = {};
    queueMicrotask(() => {
      request.result = { close() {}, transaction() {
        const tx = { objectStore() { return { getAll() {
          const read = {};
          queueMicrotask(() => { read.result = rows; read.onsuccess?.(); queueMicrotask(() => tx.oncomplete?.()); });
          return read;
        } }; } };
        return tx;
      } };
      request.onsuccess?.();
    });
    return request;
  } } };
  try {
    const loaded = await history.loadHistoryFromDb();
    assert.equal(loaded.length, rows.length);
    const map = new Map(loaded.map(item => [item.id, item]));
    assert.equal(map.get("current").signedOffAt, rows[1].signedOffAt);
    assert.equal(map.get("current").signedRevision, 4);
    for (const id of ["legacy", "stale", "invalid"]) { assert.equal(map.get(id).signedOffAt, null); assert.equal(map.get(id).signedRevision, null); }
    assert.equal(map.get("stale").reportRevision, 5);
    history.releaseHistoryPreviews(loaded);
  } finally { global.window = previous; }
});
