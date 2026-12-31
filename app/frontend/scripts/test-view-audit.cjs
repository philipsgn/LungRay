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
const Dock = require("../app/components/ViewportControlDock.tsx").default;
const Dashboard = require("../app/components/DiagnosisDashboard.tsx").default;
const Viewer = require("../app/components/HeatmapViewer.tsx").default;
const render = (Component, props) => renderToStaticMarkup(React.createElement(Component, props));
const base = {
  hasFile: true, zoom: 1, alpha: 45, brightness: 101, contrast: 100, wlPreset: "default",
  findingsCount: 7, selectedHead: "head_a", selectedClass: 1, viewMode: "raw",
};

test("Viewport withholds all scores, counts and target actions on unsafe or unknown decisions", () => {
  for (const safety of [undefined, { decision: "UNKNOWN", is_safe: true }, { decision: "REJECT", is_safe: false }]) {
    const html = render(Dock, { ...base, prediction: {
      safety, head_a_prediction: { Effusion: .91 }, head_b_tb_screening: { tb_probability: .87, is_positive: true },
    } });
    assert.doesNotMatch(html, /91%|87%|7 Findings|16 Classes|NaN/);
    assert.match(html, /15 Classes/);
    assert.match(html, /<button[^>]*disabled[^>]*><span>TB<\/span>/);
  }
});

test("Incomplete accepted response does not invent a TB cutoff, a normal finding or zero scores", () => {
  const prediction = { safety: { decision: "ACCEPT", is_safe: true } };
  const html = render(Dashboard, { ...base, prediction });
  assert.doesNotMatch(html, /τ 50.0%|Below cutoff|NORMAL|NaN|Active in viewport/);
  const dock = render(Dock, { ...base, prediction });
  assert.doesNotMatch(dock, />0%<|NaN|undefined ms/);
  assert.match(dock, /<input[^>]*id="alpha-dock"[^>]*disabled/);
  assert.match(dock, /<button[^>]*aria-pressed="false"[^>]*>Default<\/button>/);
});

test("Split comparison and CTR measurements are mutually exclusive", () => {
  const props = { original: "data:image/png;base64,AA==", heatmap: "data:image/png;base64,AQ==", alpha: 45 };
  assert.match(render(Viewer, { ...props, splitView: true }), /<button[^>]*disabled[^>]*>[^<]*<svg[^>]*lucide-ruler/);
  assert.match(render(Viewer, { ...props, ctrActive: true }), /<button[^>]*disabled[^>]*>[^<]*<svg[^>]*lucide-columns/);
});

test("Unfitted TB hides raw % and disables Viewport target and finding counts", () => {
  const { countOperatingFindings, countDetectedFindings, selectExplanationTarget } = require("../app/lib/pacsUtils.ts");
  const pred = {
    safety: { decision: "ACCEPT", is_safe: true },
    head_a_prediction: { Effusion: 0.1 },
    head_a_thresholds: { Effusion: 0.5 },
    head_b_tb_screening: { tb_probability: 0.87, threshold: null, fitted: false, is_positive: true },
  };
  const html = render(Dock, { ...base, prediction: pred });
  assert.doesNotMatch(html, /87%/);
  assert.match(html, /<button[^>]*disabled[^>]*><span>TB<\/span>/);
  assert.equal(countOperatingFindings(pred, "confirm", {}), 0);
  assert.equal(countDetectedFindings(pred, {}), 0);
  assert.equal(selectExplanationTarget(pred, [{ id: "Effusion" }], {})?.head, "head_a");
});
