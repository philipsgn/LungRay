const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");
const React = require("react");
const { renderToStaticMarkup } = require("react-dom/server");

for (const extension of [".ts", ".tsx"]) {
  require.extensions[extension] = (module, filename) => module._compile(ts.transpileModule(fs.readFileSync(filename, "utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX }
  }).outputText, filename);
}
const { buildTabSummary, collectPositivePlainFindings, plainDiseaseLabel } = require("../app/lib/plainSummary.ts");
const Report = require("../app/components/ClinicalReportPanel.tsx").default;
const Callout = require("../app/components/PlainSummaryCallout.tsx").default;

const baseSafe = {
  inference_source: "backend",
  active_model: "unified_convnext_v5_fpn64",
  safety: { decision: "ACCEPT", is_safe: true, energy_score: 6.2, entropy_score: 0.5 },
  head_a_prediction: { Nodule: 0.42, Effusion: 0.08, Cardiomegaly: 0.05 },
  head_a_thresholds: { Nodule: 0.19, Effusion: 0.25, Cardiomegaly: 0.35 },
  head_b_tb_screening: { tb_probability: 0.99, is_positive: true, threshold: null, fitted: false },
  head_c_covidx: { available: false, status: "RETIRED" },
  report: { is_blocked: false, status: "GENERATED", impression: "Review nodule." },
};

test("Plain summaries cover all 4 tabs in VN and EN with zero raw % and zero retired COVID leaks", () => {
  for (const locale of ["vi", "en"]) {
    for (const tab of ["viewport", "findings", "report", "rag"]) {
      const s = buildTabSummary(tab, {
        tab,
        prediction: baseSafe,
        locale,
        operatingMode: "confirm",
        selectedDiseaseName: "Nodule",
        auditPass: true,
        canShowImpression: true,
      });
      assert.equal(s.text.includes("%"), false, `${locale}/${tab} must not show raw %`);
      assert.doesNotMatch(s.text, /covid|head_c|sars-?cov/i, `${locale}/${tab} must not leak retired labels`);
      assert.ok(s.title.length > 3 && s.text.length > 20);
    }
  }
  assert.deepEqual(Array.from(collectPositivePlainFindings(baseSafe, {}, "confirm", "vi")), ["nốt mờ nhỏ ở phổi"]);
  assert.deepEqual(Array.from(collectPositivePlainFindings(baseSafe, {}, "confirm", "en")), ["small lung nodule"]);
  assert.equal(plainDiseaseLabel("COVID-19", "vi"), "vùng đang kiểm tra");
});

test("Locked/OOD/unavailable/withheld cases never claim normal results", () => {
  const rejected = { ...baseSafe, safety: { decision: "REJECT", is_safe: false, energy_score: 1.0, entropy_score: 0.8 } };
  const unavailable = { ...baseSafe, inference_source: "unavailable" };

  for (const pred of [rejected, unavailable]) {
    for (const locale of ["vi", "en"]) {
      for (const tab of ["viewport", "findings", "report", "rag"]) {
        const s = buildTabSummary(tab, { prediction: pred, locale, selectedDiseaseName: "Nodule" });
        assert.equal(s.tone, "locked");
        assert.doesNotMatch(s.text, /chưa ghi nhận dấu hiệu bất thường|no screening signal crossed/i);
      }
    }
  }

  const withheld = buildTabSummary("report", {
    prediction: baseSafe,
    locale: "vi",
    withheldReason: "Low focus",
    canShowImpression: false,
  });
  assert.equal(withheld.tone, "caution");
  assert.doesNotMatch(withheld.text, /chưa thấy dấu hiệu bất thường/i);
});

test("Uncalibrated TB (fitted=false) never appears as a positive plain-language finding", () => {
  const tbOnly = {
    ...baseSafe,
    head_a_prediction: { Nodule: 0.05 },
    head_a_thresholds: { Nodule: 0.3 },
    head_b_tb_screening: { tb_probability: 0.99, is_positive: true, threshold: 0.5, fitted: false },
  };
  assert.deepEqual(Array.from(collectPositivePlainFindings(tbOnly, {}, "confirm", "vi")), []);
  const s = buildTabSummary("findings", { prediction: tbOnly, locale: "vi", operatingMode: "confirm" });
  assert.equal(s.tone, "caution");
  assert.doesNotMatch(s.text, /lao phổi/i);
  assert.match(s.text, /chưa có ngưỡng đánh giá riêng/);
});

test("Hardened edge cases: pending audit, invalid ratio, empty scores, missing report status, explaining state", () => {
  const vpPending = buildTabSummary("viewport", { prediction: baseSafe, locale: "vi", selectedDiseaseName: "Nodule", auditPass: null });
  assert.equal(vpPending.tone, "caution");

  const vpInvalid = buildTabSummary("viewport", { prediction: baseSafe, locale: "en", selectedDiseaseName: "Nodule", auditPass: true, inLungRatio: 1.5 });
  assert.equal(vpInvalid.tone, "caution");

  const ragInvalid = buildTabSummary("rag", { prediction: baseSafe, locale: "vi", selectedDiseaseName: "Nodule", inLungRatio: Number.NaN });
  assert.equal(ragInvalid.tone, "locked");

  const emptyPred = { ...baseSafe, head_a_prediction: {}, head_b_tb_screening: undefined };
  const fEmpty = buildTabSummary("findings", { prediction: emptyPred, locale: "en", operatingMode: "confirm" });
  assert.equal(fEmpty.tone, "caution");
  assert.doesNotMatch(fEmpty.text, /no screening signal crossed/i);

  const missingStatus = { ...baseSafe, report: { is_blocked: false, impression: "OK" } };
  const rMissing = buildTabSummary("report", { prediction: missingStatus, locale: "en", canShowImpression: true });
  assert.equal(rMissing.tone, "caution");
  assert.match(rMissing.text, /withheld/i);

  const rExplaining = buildTabSummary("report", { prediction: baseSafe, locale: "vi", isExplaining: true });
  assert.equal(rExplaining.tone, "idle");
});

const cleared = { prediction: baseSafe, locale: "en", canShowImpression: true, auditPass: true, inLungRatio: .8 };

test("Report and references use report cutoffs even when Findings defaults to confirm", () => {
  const prediction = { ...baseSafe, operating_thresholds: { Nodule: { triage: .19, confirm: .7 } } };
  const ctx = { ...cleared, prediction };
  assert.doesNotMatch(buildTabSummary("findings", ctx).text, /nodule/i);
  assert.match(buildTabSummary("findings", { ...ctx, operatingMode: "triage" }).text, /nodule/i);
  for (const tab of ["report", "rag"]) assert.match(buildTabSummary(tab, ctx).text, /nodule/i);
});

test("A short list never describes additional positives as below cutoff", () => {
  const prediction = { ...baseSafe, head_a_prediction: { Mass: .9, Nodule: .8, Effusion: .7, Edema: .6 },
    head_a_thresholds: { Mass: .2, Nodule: .2, Effusion: .2, Edema: .2 } };
  for (const locale of ["en", "vi"]) {
    const s = buildTabSummary("findings", { ...cleared, prediction, locale });
    assert.doesNotMatch(s.text, /remaining evaluated items are below|còn lại hiện chưa vượt/i);
    assert.match(s.text, /including|bao gồm/i);
  }
});

test("Unknown, retired and unfitted targets cannot inject public text or masquerade as NIH findings", () => {
  for (const id of ["head_c", "Head C", "COVID-19", "U07.1", "90% FastAPI src/private.json", "constructor", "Tuberculosis"]) {
    const prediction = { ...baseSafe, head_a_prediction: { [id]: .9 }, head_a_thresholds: { [id]: .1 } };
    assert.equal(collectPositivePlainFindings(prediction).length, 0);
    for (const locale of ["en", "vi"]) {
      for (const tab of ["viewport", "findings", "report", "rag"]) {
        const s = buildTabSummary(tab, { ...cleared, prediction, locale, selectedDiseaseName: id });
        assert.doesNotMatch(s.title + s.text, /%|FastAPI|private|covid|head[ _]c|U07|undefined|tuberculosis|lao phổi/i);
      }
    }
  }
});

test("Invalid scores, cutoffs and indeterminate TB decisions cannot imply a result", () => {
  const tb = { fitted: true, tb_probability: .9, threshold: .5, is_positive: true };
  const predictions = [
    ...[{ tb_probability: 1.2 }, { tb_probability: -1 }, { threshold: -1 }, { threshold: 2 },
      { is_positive: null }, { is_positive: false }].map(patch =>
      ({ ...baseSafe, head_a_prediction: {}, head_b_tb_screening: { ...tb, ...patch } })),
    ...[-.1, 1.1, NaN, Infinity, null, "0.8"].flatMap(value => [
      { ...baseSafe, head_a_prediction: { Nodule: value }, head_b_tb_screening: undefined },
      { ...baseSafe, head_a_prediction: { Nodule: .8 }, operating_thresholds: { Nodule: { confirm: value } }, head_b_tb_screening: undefined },
    ]),
  ];
  for (const prediction of predictions) {
    assert.equal(collectPositivePlainFindings(prediction).length, 0);
    const s = buildTabSummary("findings", { ...cleared, prediction });
    assert.equal(s.tone, "caution");
    assert.doesNotMatch(s.text, /tuberculosis|no screening signal|below cutoff/i);
  }
  assert.match(buildTabSummary("findings", { ...cleared, prediction: { ...baseSafe, head_b_tb_screening: tb } }).text, /tuberculosis/i);
});

test("Unverified focus never gives a safe overlay or a case-specific reference takeaway", () => {
  for (const patch of [{ auditPass: null }, { auditPass: false }, { isExplaining: true }, { maskWarning: "proxy" },
    { noActivation: true }, ...[null, undefined, -.1, .799, 1.01, NaN].map(inLungRatio => ({ inLungRatio }))]) {
    const ctx = { ...cleared, ...patch };
    assert.notEqual(buildTabSummary("viewport", ctx).tone, "safe");
    assert.notEqual(buildTabSummary("rag", ctx).tone, "safe");
    assert.doesNotMatch(buildTabSummary("rag", ctx).text, /nodule/i);
    assert.doesNotMatch(buildTabSummary("report", ctx).text, /nodule/i);
  }
  assert.equal(buildTabSummary("viewport", cleared).tone, "safe");
  for (const patch of [{ canShowImpression: undefined }, { canShowImpression: false }, { withheldReason: "hold" },
    ...[undefined, { is_blocked: false }, { is_blocked: false, status: "BLOCKED" },
      { is_blocked: true, status: "GENERATED" }].map(report => ({ prediction: { ...baseSafe, report } }))]) {
    for (const tab of ["report", "rag"]) assert.doesNotMatch(buildTabSummary(tab, { ...cleared, ...patch }).text, /nodule/i);
  }
});

test("Withheld impressions cannot reappear through prefilled review notes", () => {
  const props = { ...cleared, canSignOff: true, canExport: true, customImpression: baseSafe.report.impression,
    onImpressionChange() {}, filename: "scan.png", selectedModel: "standard" };
  const render = patch => renderToStaticMarkup(React.createElement(Report, { ...props, ...patch }));
  for (const patch of [{ isExplaining: true }, { withheldReason: "Focus unavailable" },
    { prediction: { ...baseSafe, inference_source: "unavailable" } },
    { prediction: { ...baseSafe, safety: { decision: "REJECT", is_safe: false } } },
    ...[undefined, "BLOCKED"].map(status => ({ prediction: { ...baseSafe, report: { ...baseSafe.report, status } } }))]) {
    const html = render(patch);
    assert.doesNotMatch(html, /Review nodule\.|small lung nodule/i);
    for (const id of ["report-print", "report-pdf", "report-signoff"]) {
      assert.match(html, new RegExp('<button[^>]*data-testid="' + id + '"[^>]*disabled'));
    }
  }
  assert.match(render({ withheldReason: "Focus unavailable", customImpression: "Independent note" }), /Independent note/);
  assert.match(render({}), /<textarea[^>]*>Review nodule\.<\/textarea>/);
});

test("Rendered bilingual callouts exclude raw percentages, retired labels and internal details", () => {
  const unsafeText = "98% head_c COVID-19 FastAPI src/private.json";
  for (const locale of ["vi", "en"]) {
    for (const tab of ["viewport", "findings", "report", "rag"]) {
      for (const patch of [{}, { maskWarning: unsafeText }, { withheldReason: unsafeText }, { auditPass: null },
        { prediction: { ...baseSafe, safety: { decision: "REJECT", is_safe: false, rejection_reasons: [unsafeText] } } }]) {
        const html = renderToStaticMarkup(React.createElement(Callout, { ...cleared, tab, locale, selectedDiseaseName: unsafeText, ...patch }));
        assert.doesNotMatch(html, /%|head_c|covid|fastapi|private\.json/i);
      }
    }
  }
});

test("All 4 Demo tabs keep existing % dashboards while mounting PlainSummaryCallout", () => {
  const pageSrc = fs.readFileSync(path.resolve(__dirname, "../app/page.tsx"), "utf8");
  const dashSrc = fs.readFileSync(path.resolve(__dirname, "../app/components/DiagnosisDashboard.tsx"), "utf8");
  const repSrc = fs.readFileSync(path.resolve(__dirname, "../app/components/ClinicalReportPanel.tsx"), "utf8");

  assert.match(pageSrc, /<PlainSummaryCallout tab="viewport"/);
  assert.match(pageSrc, /<PlainSummaryCallout tab="rag"/);
  assert.match(dashSrc, /<PlainSummaryCallout tab="findings"/);
  assert.match(dashSrc, /ScoreMeter/);
  assert.match(repSrc, /<PlainSummaryCallout tab="report"/);
  assert.match(repSrc, /ICD-10/);
});
