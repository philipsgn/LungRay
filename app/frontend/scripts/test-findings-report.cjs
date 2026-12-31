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
const Dashboard = require("../app/components/DiagnosisDashboard.tsx").default;
const Report = require("../app/components/ClinicalReportPanel.tsx").default;
const { LocaleProvider } = require("../app/lib/locale.tsx");
const prediction = () => ({
  active_model: "convnext_tiny", model_display_name: "AG-ConvNeXt-Tiny 512", inference_time_ms: 423,
  safety: { decision: "ACCEPT", is_safe: true, rejection_reasons: [] },
  head_a_prediction: { Cardiomegaly: .42 }, head_a_thresholds: { Cardiomegaly: .37 },
  head_b_tb_screening: { tb_probability: .82, threshold: .95, is_positive: false },
  head_c_covidx: { covid_probability: .95, threshold: .6123, model_is_positive: true, is_positive: false,
    status: "EXPLORATORY", guardrail_reasons: ["Only 23% of energy is inside lung mask."] },
  report: { status: "GENERATED", is_blocked: false, impression: "SOURCE_MEDICAL_IMPRESSION", recommendations: ["Original medical recommendation."], disclaimer: "Research only." },
});
const dashboardProps = data => ({ prediction: data, selectedHead: "head_a", selectedClass: 1, onSelectPathology() {} });
const reportProps = data => ({ prediction: data, filename: "sample.png", selectedModel: "convnext_tiny", previewUrl: null,
  heatmapUrl: null, targetDiseaseName: "Cardiomegaly", inLungRatio: .23, maskWarning: "", isExplaining: false,
  customImpression: "", onImpressionChange() {}, signedOffAt: null, canSignOff: false, canExport: false,
  withheldReason: "XAI conclusion withheld", onSignOff() {}, onOpenRag() {}, reportRevision: 3 });
const render = (Component, props) => renderToStaticMarkup(React.createElement(Component, props));
const buttonTag = (html, id) => html.match(new RegExp(`<button[^>]*data-testid="${id}"[^>]*>`))[0];

test("Findings display calibrated NIH/TB cutoffs and omit retired Head C (COVID-19)", () => {
  const html = render(Dashboard, dashboardProps(prediction()));
  assert.match(html, /95.0%/);
  assert.match(html, /82.0%/);
  assert.match(html, /HEAD B · TB/);
  assert.doesNotMatch(html, /covid-screening-card|COVID-19|HEAD C|COVID Suspect|Nature MI|Confidence:/i);
});

test("Rejected or unknown-safety findings do not present zero scores as clinical clearance", () => {
  for (const safety of [{ decision: "REJECT", is_safe: false, rejection_reasons: ["Actual source rejection"] }, undefined]) {
    const data = prediction(); data.safety = safety;
    const html = render(Dashboard, dashboardProps(data));
    assert.match(html, /Blocked · 0 findings/);
    assert.doesNotMatch(html, /COVID Clear|TB Clear|Above cutoff|9.04/);
    if (safety) assert.match(html, /Actual source rejection/);
  }
});

test("Withheld report hides automated impression and disables all conclusion actions", () => {
  const html = render(Report, reportProps(prediction()));
  assert.match(html, /XAI conclusion withheld/);
  assert.doesNotMatch(html, /SOURCE_MEDICAL_IMPRESSION/);
  for (const id of ["report-signoff", "report-print", "report-pdf"]) assert.match(buttonTag(html,id), /\sdisabled(?:=|\s|>)/);
  assert.match(html, /not an authenticated clinical signature/);
});

test("Allowed report actions follow shared capabilities and retain source medical text", () => {
  const props = { ...reportProps(prediction()), withheldReason: null, canSignOff: true, canExport: true };
  const html = render(Report, props);
  assert.match(html, /SOURCE_MEDICAL_IMPRESSION/);
  assert.match(html, /Original medical recommendation/);
  for (const id of ["report-signoff", "report-print", "report-pdf"]) assert.doesNotMatch(buttonTag(html,id), /\sdisabled(?:=|\s|>)/);
  assert.match(html, /42.0%.*37.0%/);
});

test("Vietnamese report interface keeps medical source content unchanged", () => {
  const props = { ...reportProps(prediction()), withheldReason: null, canSignOff: true, canExport: true };
  const html = renderToStaticMarkup(React.createElement(LocaleProvider, null, React.createElement(Report,props)));
  assert.match(html, /Bản đọc hỗ trợ theo ca/);
  assert.match(html, /SOURCE_MEDICAL_IMPRESSION/);
  assert.match(html, /Original medical recommendation/);
  assert.doesNotMatch(html, /Chữ ký lâm sàng đã xác thực/);
});


test("Legacy unavailable Head C payload stays completely absent from findings UI", () => {
  const data = prediction(); data.head_c_covidx = { available: false, status: "UNAVAILABLE" };
  const html = render(Dashboard, dashboardProps(data));
  assert.doesNotMatch(html, /covid-screening-card|COVID-19|HEAD C/i);
  assert.match(html, /tb-screening-card/);
});


test("Unknown or inconsistent backend safety never renders NIH findings rows", () => {
  for (const safety of [undefined, { decision: "ACCEPT", is_safe: false }, { decision: "REJECT", is_safe: true }]) {
    const data = prediction(); data.safety = safety;
    const html = render(Report, reportProps(data));
    assert.doesNotMatch(html, /NIH-14 findings summary|<table/);
  }
});

test("Signed demo report offers an explicit new-revision editing action", () => {
  const props = { ...reportProps(prediction()), signedOffAt: "12/12/2026, 12:00:00", signedRevision: 3,
    canExport: true, withheldReason: null, onReopenReview() {} };
  const html = render(Report, props);
  assert.match(html, /Demo reviewed/);
  assert.match(html, /data-testid="report-reopen"/);
  assert.match(html, /Reopen as new revision/);
  assert.match(buttonTag(html,"report-signoff"), /\sdisabled(?:=|\s|>)/);
});

test("Findings dashboard stratifies 14 NIH labels into 6 core, 3 airspace, 5 research tiers and drops Head C", () => {
  const { NIH_14_DISEASES } = require("../app/components/DiagnosisDashboard.tsx");
  const counts = { core: 0, airspace: 0, research: 0 };
  for (const d of NIH_14_DISEASES) counts[d.tier]++;
  assert.deepEqual(counts, { core: 6, airspace: 3, research: 5 });
  const html = render(Dashboard, dashboardProps(prediction()));
  assert.doesNotMatch(html, /covid-screening-card|COVID-19|HEAD C/i);
  assert.match(html, /Core \(6\)/);
  assert.match(html, /Airspace \(3\)/);
  assert.match(html, /Research-Only \(5\)/);
});


test("Unfitted TB and missing confirm cutoffs remain undecided", () => {
  const data = prediction();
  data.active_model = "unified_convnext_v5_fpn64";
  data.head_b_tb_screening = { tb_probability: .98, threshold: null, is_positive: null, fitted: false };
  data.operating_thresholds = { Cardiomegaly: { triage: .37, confirm: null, fitted: true } };
  const html = render(Dashboard, dashboardProps(data));
  assert.match(html, /No TB cutoff is available/);
  assert.doesNotMatch(html, /37\.0%|NaN|Above cutoff|Below cutoff/);
});
