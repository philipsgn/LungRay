const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const ts = require("typescript");
require.extensions[".ts"] = (module, filename) => module._compile(ts.transpileModule(fs.readFileSync(filename, "utf8"), {
  compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
}).outputText, filename);
const { selectExplanationTarget, pacsHistoryItem, resolveDiseaseThreshold } = require("../app/lib/pacsUtils.ts");
const { deriveCaseCapabilities } = require("../app/lib/casePolicy.ts");
const { predictImage } = require("../app/lib/api.ts");
const safety = { decision: "ACCEPT", is_safe: true };

test("A lower score exceeding its own cutoff takes precedence over a below-cutoff maximum", () => {
  const diseases = [{ id: "Effusion" }, { id: "Hernia" }];
  const prediction = { head_a_prediction: { Effusion: .42, Hernia: .04 }, head_a_thresholds: { Effusion: .44, Hernia: .03 } };
  assert.deepEqual(selectExplanationTarget(prediction, diseases, {}), {
    head: "head_a", index: 1, name: "Hernia", score: .04, positive: true,
  });
  prediction.head_b_tb_screening = { is_positive: true, tb_probability: .15, threshold: .10 };
  assert.equal(selectExplanationTarget(prediction, diseases, {}).head, "head_b");
  assert.equal(selectExplanationTarget({head_a_prediction: { Effusion: Infinity, Hernia: -1 }}, diseases, {}), null);
  assert.ok(Number.isNaN(resolveDiseaseThreshold({}, "unknown", {})));
  assert.ok(Number.isNaN(resolveDiseaseThreshold({ active_model: "convnext_tiny" }, "Edema", { Edema: .45 })));
});

test("Contradictory or missing report and audit authorization cannot enable export", () => {
  const input = { prediction: { safety, report: { is_blocked: false, status: "GENERATED" } },
    busy: false, inLungRatio: .92, auditPass: true, maskWarning: "", noActivation: false };
  assert.equal(deriveCaseCapabilities(input).canExport, true);
  for (const report of [undefined, {}, { status: "BLOCKED", is_blocked: false }]) {
    assert.equal(deriveCaseCapabilities({ ...input, prediction: { safety, report } }).canSignOff, false);
  }
  assert.equal(deriveCaseCapabilities({ ...input, auditPass: undefined }).canExport, false);
});

test("Unverified historical studies discard overlays and signed review metadata", () => {
  const item = { prediction: {}, selectedHead: "head_a", selectedDiseaseName: "Effusion", summaryLabel: "Effusion",
    heatmapUrl: "cam", contourUrl: "contour", auditPass: true, signedOffAt: "yesterday", customImpression: "old" };
  const restored = pacsHistoryItem(item);
  for (const field of ["heatmapUrl", "contourUrl", "auditPass", "signedOffAt"]) assert.equal(restored[field], null);
  assert.equal(restored.tone, "rejected");
  assert.equal(restored.customImpression, "");
  const legacy = pacsHistoryItem({ ...item, prediction: { safety, report: {
    disclaimer: "Head C", anatomical_locations: ["COVID-19", "apex"], impression: "Review",
  } }, customImpression: "Edited COVID-19 impression" });
  assert.doesNotMatch(JSON.stringify(legacy), /covid|head c/i);
  assert.deepEqual(legacy.prediction.report.anatomical_locations, ["apex"]);
});

test("The Demo requests the public prediction contract", async () => {
  const original = global.fetch;
  try {
    let url;
    global.fetch = async endpoint => { url = new URL(endpoint); return Response.json({}); };
    await predictImage(new File(["fixture"], "study.png"), "standard");
    assert.equal(url.searchParams.get("demo"), "true");
  } finally { global.fetch = original; }
});

test("Canceling a new explanation invalidates the prior map and never reuses another study ID", async () => {
  const source = fs.readFileSync(require.resolve("../app/hooks/usePacsController.ts"), "utf8");
  const tree = ts.createSourceFile("controller.ts", source, ts.ScriptTarget.Latest, true);
  let initializer;
  function visit(node) {
    if (ts.isVariableDeclaration(node) && node.name.getText(tree) === "fetchExplanation") initializer = node.initializer.getText(tree);
    ts.forEachChild(node, visit);
  }
  visit(tree);
  const patches = [];
  const context = {
    exports: {}, AbortController, availableModels: ["standard"], selectedModel: "standard",
    activeHistoryRef: { current: "new" }, caseVersion: { current: 3 }, revisionRef: { current: 4 },
    explanationRequest: { current: null }, explanationVersion: { current: 0 }, lastExplanation: { current: null },
    privacyReceiptRef: { current: null }, tr: (_vi, en) => en,
    prediction: { study_id: "previous" }, reviseReport() {}, updateHistory(id, patch) { patches.push({id, patch}); },
    explainImage: async (...args) => {
      assert.equal(args[7], null);
      assert.equal(args[8], null);
      context.explanationRequest.current.abort();
      return { target_head: "head_a", target_class: 2, heatmap_base64: "stale" };
    },
  };
  for (const setter of ["SelectedHead", "SelectedClass", "SelectedDiseaseName", "ClinicalGrounding",
    "IsExplaining", "HeatmapUrl", "NoActivation", "MaskWarning", "ContourUrl", "InLungRatio", "ExplanationAuditPass", "Error"]) {
    context["set" + setter] = () => {};
  }
  require("node:vm").runInNewContext(ts.transpileModule(`exports.run=${initializer}`, {
    compilerOptions: { target: ts.ScriptTarget.ES2022 },
  }).outputText, context);
  await context.exports.run({}, "head_a", 2, "Effusion", true, "standard", null);
  assert.equal(patches.length, 1);
  assert.equal(patches[0].id, "new");
  for (const field of ["heatmapUrl", "contourUrl", "inLungRatio", "auditPass", "signedRevision"]) {
    assert.equal(patches[0].patch[field], null);
  }
});
