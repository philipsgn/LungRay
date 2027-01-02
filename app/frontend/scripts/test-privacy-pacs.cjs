const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const APP_DIR = path.resolve(__dirname, "..", "app");

function readApp(relPath) {
  return fs.readFileSync(path.join(APP_DIR, relPath), "utf8");
}

const RULE_12_FORBIDDEN_RE =
  /(?:\bONNX\b|\bRapidOCR\b|\bHMAC\b|\bSHA-256\b|\bFastAPI\b|\bDocker\b|\bSQLAlchemy\b|\bvn_strict_v1\.yaml\b|\bmeddeid_burnin_vn_v3\b|\bMEDDEID_K_PROJECT\b)/i;

test("frontend accepts DICOM without raw preview and disables edgeFallback for DICOM/privacy errors", () => {
  const dropzone = readApp("components/UploadDropzone.tsx");
  assert.match(dropzone, /\.dcm,application\/dicom/);
  assert.match(dropzone, /!\/\\\.dcm\$\/i\.test\(file\.name\)/);

  const api = readApp("lib/api.ts");
  assert.match(api, /export function isDicomUpload\(file: File\)/);
  assert.match(api, /if \(file && isDicomUpload\(file\)\) return false;/);
  assert.match(api, /\[413, 415, 422\]\.includes\(error\.status\)/);
  assert.match(api, /PRIVACY_BLOCKED/);
  assert.match(api, /PRIVACY_UNAVAILABLE/);
  assert.match(api, /privacy_receipt/);
});

test("extensionless PACS files are treated as non-previewable DICOM while rasters and bare mocks stay compatible", () => {
  const ts = require("typescript");
  const prev = require.extensions[".ts"];
  require.extensions[".ts"] = (module, filename) =>
    module._compile(
      ts.transpileModule(fs.readFileSync(filename, "utf8"), {
        compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022 },
      }).outputText,
      filename
    );
  try {
    const api = require(path.join(APP_DIR, "lib", "api.ts"));
    assert.equal(api.isDicomUpload(new File(["raw"], "IM_0001", { type: "" })), true);
    assert.equal(api.isDicomUpload(new File(["raw"], "scan.dcm", { type: "" })), true);
    assert.equal(api.isDicomUpload(new File(["raw"], "scan", { type: "application/dicom" })), true);
    assert.equal(api.isDicomUpload(new File(["png"], "chest.png", { type: "image/png" })), false);
    assert.equal(api.isDicomUpload(new File(["jpg"], "chest.jpg", { type: "" })), false);
    assert.equal(api.isDicomUpload({}), false);
  } finally {
    require.extensions[".ts"] = prev;
  }
});

test("scanHistoryDb never persists or hydrates raw DICOM or extensionless binary records", () => {
  const db = readApp("lib/scanHistoryDb.ts");
  assert.match(db, /if \(\/\\\.dcm\$\/i\.test\(record\.filename\) \|\| mimeType === "application\/dicom" \|\| !isLegacyRaster\) continue;/);
  assert.match(db, /if \(!safeName \|\| !safeFile\)/);
});

test("usePacsController resets privacy state on cancel, model switch, and failsafe toggle", () => {
  const ctrl = readApp("hooks/usePacsController.ts");
  assert.match(ctrl, /setPrivacyState\(prev => \(prev === "checking" \? \(file \? "selected" : "idle"\) : prev\)\)/);
  assert.equal((ctrl.match(/privacyReceiptRef\.current = null;\s*setPrivacySummary\(null\);\s*setPrivacyState\(file \? "selected" : "idle"\);/g) || []).length >= 2, true);
});

test("usePacsController enforces privacy state machine and allows analyzing unpreviewed DICOM", () => {
  const ctrl = readApp("hooks/usePacsController.ts");
  assert.match(ctrl, /if \(!file \|\| isDicomUpload\(file\)\) \{ setPreviewUrl\(null\); return; \}/);
  assert.match(ctrl, /const handleAnalyze = async \(\) => \{\s*if \(!file\) return;/);
  assert.match(ctrl, /setPrivacyState\("checking"\)/);
  assert.match(ctrl, /setPrivacyState\("clean"\)/);
  assert.match(ctrl, /setPrivacyState\("quarantined"\)/);
  assert.match(ctrl, /setPrivacyState\("unavailable"\)/);
  assert.match(ctrl, /base64PngToFile\(rawResult\.sanitized_image_base64, safeName\)/);
  assert.match(ctrl, /sanitized_image_base64: undefined/);
  assert.match(ctrl, /privacy_receipt: undefined/);
});

test("public Demo privacy copy obeys Rule 12 and includes current Vietnamese legal review notice", () => {
  const page = readApp("page.tsx");
  const dropzone = readApp("components/UploadDropzone.tsx");
  const ctrl = readApp("hooks/usePacsController.ts");

  assert.match(page, /Luật 91\/2025\/QH15/);
  assert.match(page, /Nghị định 356\/2025\/NĐ-CP/);
  assert.match(page, /Nghị định 13\/2023\/NĐ-CP/);
  assert.match(page, /<span role="note" className="pacs-pill-summary">/);
  assert.match(page, /Không tải dữ liệu người bệnh thực/);
  assert.doesNotMatch(page, /<summary[^>]*role=/);
  assert.match(page, /key=\{`toolbar-\$\{c\.caseVersion\.current\}`\}/);
  assert.match(page, /privacy-quarantine-card/);
  assert.match(page, /privacy-clean-banner/);
  assert.match(page, /c\.displayStudyName/);

  for (const [name, src] of [
    ["page.tsx", page],
    ["UploadDropzone.tsx", dropzone],
    ["usePacsController.ts", ctrl],
  ]) {
    assert.equal(
      RULE_12_FORBIDDEN_RE.test(src),
      false,
      `Forbidden internal privacy/backend token leaked into ${name}`
    );
  }
});
