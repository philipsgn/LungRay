const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");

require.extensions[".ts"] = (module, filename) =>
  module._compile(
    ts.transpileModule(fs.readFileSync(filename, "utf8"), {
      compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
    }).outputText,
    filename
  );

const {
  resolveOperatingThreshold,
  classifyOperatingTier,
  countOperatingFindings,
} = require("../app/lib/pacsUtils.ts");

test("resolveOperatingThreshold prefers backend dual Platt-L2 thresholds over static fallbacks", () => {
  const prediction = {
    head_a_thresholds: { Cardiomegaly: 0.45 },
    operating_thresholds: {
      Cardiomegaly: { triage: 0.283167, confirm: 0.484121, provenance: "phase_a_platt_l2_v2" },
    },
  };
  assert.equal(resolveOperatingThreshold("Cardiomegaly", "triage", prediction, { Cardiomegaly: 0.99 }), 0.283167);
  assert.equal(resolveOperatingThreshold("Cardiomegaly", "confirm", prediction, { Cardiomegaly: 0.99 }), 0.484121);
});

test("resolveOperatingThreshold never fabricates 0.8x cutoffs when triage is null", () => {
  const prediction = {
    head_a_thresholds: { Mass: 0.40 },
    operating_thresholds: { Mass: { triage: null, confirm: 0.40, provenance: "model_native_threshold" } },
  };
  assert.equal(resolveOperatingThreshold("Mass", "confirm", prediction, { Mass: 0.35 }), 0.40);
  assert.ok(Number.isNaN(resolveOperatingThreshold("Mass", "triage", prediction, { Mass: 0.35 })));
  prediction.operating_thresholds.Mass = { triage: 0.25, confirm: null };
  assert.ok(Number.isNaN(resolveOperatingThreshold("Mass", "confirm", prediction, {})));
  prediction.operating_thresholds.Mass = { triage: null, confirm: null };
  assert.equal(classifyOperatingTier(0.99, "Mass", prediction, {}), "NORMAL");
  assert.equal(resolveOperatingThreshold("Edema", "triage", null, { Edema: 0.46 }), 0.46);
});

test("classifyOperatingTier partitions scores into NORMAL, TRIAGE, and CONFIRM accurately", () => {
  const prediction = {
    operating_thresholds: {
      Effusion: { triage: 0.10, confirm: 0.25 },
    },
  };
  assert.equal(classifyOperatingTier(0.05, "Effusion", prediction, {}), "NORMAL");
  assert.equal(classifyOperatingTier(0.10, "Effusion", prediction, {}), "TRIAGE");
  assert.equal(classifyOperatingTier(0.249, "Effusion", prediction, {}), "TRIAGE");
  assert.equal(classifyOperatingTier(0.25, "Effusion", prediction, {}), "CONFIRM");
  assert.equal(classifyOperatingTier(undefined, "Effusion", prediction, {}), "NORMAL");
  assert.equal(classifyOperatingTier(NaN, "Effusion", prediction, {}), "NORMAL");
});

test("countOperatingFindings matches active operating mode and zeros on unsafe cases", () => {
  const prediction = {
    safety: { decision: "ACCEPT", is_safe: true },
    head_a_prediction: { Effusion: 0.15, Cardiomegaly: 0.55 },
    operating_thresholds: {
      Effusion: { triage: 0.10, confirm: 0.25 },
      Cardiomegaly: { triage: 0.28, confirm: 0.48 },
    },
  };
  assert.equal(countOperatingFindings(prediction, "triage", {}), 2);
  assert.equal(countOperatingFindings(prediction, "confirm", {}), 1);
  assert.equal(countOperatingFindings({ ...prediction, safety: { decision: "REJECT", is_safe: false } }, "triage", {}), 0);
});
