const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const ts = require("typescript");
const vm = require("node:vm");

function loadPlainSummary() {
  const pacsPath = path.resolve(__dirname, "../app/lib/pacsUtils.ts");
  const plainPath = path.resolve(__dirname, "../app/lib/plainSummary.ts");
  const compile = (filePath) =>
    ts.transpileModule(fs.readFileSync(filePath, "utf8"), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
    }).outputText;

  const pacsMod = { exports: {} };
  vm.runInNewContext(compile(pacsPath), { exports: pacsMod.exports, module: pacsMod, require });
  const plainMod = { exports: {} };
  vm.runInNewContext(compile(plainPath), {
    exports: plainMod.exports,
    module: plainMod,
    require: (name) => (name === "./pacsUtils" ? pacsMod.exports : require(name)),
  });
  return plainMod.exports;
}

const { buildTabSummary, collectPositivePlainFindings, plainDiseaseLabel } = loadPlainSummary();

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
