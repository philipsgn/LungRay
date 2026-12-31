const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");
for (const extension of [".ts", ".tsx"]) {
  require.extensions[extension] = (module, filename) => module._compile(ts.transpileModule(fs.readFileSync(filename, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX }
  }).outputText, filename);
}
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");
const Report = require("../app/components/ClinicalReportPanel.tsx").default;
const Assistant = require("../app/components/ClinicalRagAssistant.tsx").default;
const { hasCitedExtracts } = require("../app/lib/ragPresentation.ts");
const safe = { decision: "ACCEPT", is_safe: true };
const report = { is_blocked: false, impression: "CASE_SUMMARY", recommendations: ["CASE_ACTION"] };
const render = (Component, props) => renderToStaticMarkup(React.createElement(Component, props));

test("Rejected, unknown and withheld reports suppress recommendations and sign-off even with stale permissions", () => {
  for (const prediction of [{ report }, { safety: { decision: "REJECT", is_safe: false }, report },
    { safety: safe, report: { ...report, is_blocked: true } }]) {
    const html = render(Report, { prediction, canExport: true, canSignOff: true });
    assert.doesNotMatch(html, /CASE_ACTION|CASE_SUMMARY/);
    for (const id of ["report-signoff", "report-print", "report-pdf"]) {
      assert.match(html, new RegExp(`data-testid="${id}"[^>]*disabled`));
    }
  }
});

test("Invalid audit data locks knowledge and cannot reuse a missing-ratio session", () => {
  const prediction = { safety: safe, report };
  for (const ratio of [NaN, Infinity, -1, 1.1]) {
    assert.notEqual(Assistant({ prediction, ratio }).key, Assistant({ prediction, ratio: null }).key);
    assert.doesNotMatch(render(Assistant, { prediction, ratio }), /<form/);
  }
});

test("Only cited source extracts qualify for the source check badge", () => {
  const text = "Effusion: Blunting of the sulcus.";
  const result = { answer: `${text} [effusion]`, citations: ["source"],
    retrieval_chunks: [{ text, chunk_id: "effusion", citations: ["source"] }] };
  assert.equal(hasCitedExtracts(result), true);
  for (const patch of [{ answer: "Context only" }, { answer: "Unrelated claim. [effusion]" },
    { citations: [] }, { citations: ["other"] }, { retrieval_chunks: [] }]) {
    assert.equal(hasCitedExtracts({ ...result, ...patch }), false);
  }
});
