const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const FRONTEND_ROOT = path.resolve(__dirname, "..");
const REPORT_DIR = path.join(FRONTEND_ROOT, "app", "report");
const PUBLIC_DIR = path.join(FRONTEND_ROOT, "public");

function readUtf8(relPath) {
  return fs.readFileSync(path.join(REPORT_DIR, relPath), "utf8");
}

test("arXiv /report page removes snap-scroll and obsolete slide components", () => {
  const pageSrc = readUtf8("page.tsx");
  assert.doesNotMatch(pageSrc, /snap-mandatory|snap-y/);
  assert.match(pageSrc, /Stage1ArchitectureDiagram/);
  assert.match(pageSrc, /Stage2SafetyRagDiagram/);
  assert.match(pageSrc, /PaperFigureLightbox/);
  assert.match(pageSrc, /window\.print\(\)/);
  assert.match(pageSrc, /IntersectionObserver/);
  assert.match(pageSrc, /aria-current=/);
  assert.match(pageSrc, /aria-label=\{copy\.buttons\.printPdf\}/);
  assert.match(pageSrc, /Six Mandatory Scientific Disclosures/);
  assert.match(pageSrc, /6 giới hạn khoa học bắt buộc công bố/);
  for (const oldFile of ["HeroSection.tsx", "BenchmarkSection.tsx", "NavigationDots.tsx"]) {
    assert.equal(fs.existsSync(path.join(REPORT_DIR, "components", oldFile)), false, `${oldFile} should be removed`);
  }
});

test("print CSS scopes button hiding to .pacs-shell so /report figures print visibly", () => {
  const css = fs.readFileSync(path.join(FRONTEND_ROOT, "app", "globals.css"), "utf8");
  const printBlockMatch = css.match(/@media print\s*\{[\s\S]*?\n\}/);
  assert.ok(printBlockMatch, "Expected @media print block in globals.css");
  const printBlock = printBlockMatch[0];
  assert.doesNotMatch(printBlock, /(^|,)\s*button\s*(,|\{)/m, "Global print rule must not hide bare button elements");
  assert.match(printBlock, /\.pacs-shell\s+button/);
});

test("SVG diagrams match MultiscaleFPNSpatialHead, inequalities, operating targets, and RAG audit", () => {
  const d = readUtf8("components/PaperDiagrams.tsx");
  assert.match(d, /GELU/);
  assert.doesNotMatch(d, /SiLU/);
  assert.match(d, /Concat\(P3,\s*P2↓\)→256ch/);
  assert.match(d, /DW3×3→1×1→GN→GELU/);
  assert.match(d, /Δ macro AUROC ≥ −0\.005/);
  assert.doesNotMatch(d, /Δ macro AUROC ≤ −0\.005/);
  assert.match(d, /parity tol ≤ 1e−5/);
  assert.doesNotMatch(d, /Exact 0\.0 parity/);
  assert.match(d, /Spec≥0\.98/);
  assert.match(d, /pos≥20/);
  assert.match(d, /Nodule C PPV 0\.375/);
  assert.match(d, /40 golden \(36 ret\): R@3 1\.00, CP 0\.90/);
  assert.match(d, /24 adv \(5 ret\): R@3 0\.90, CP 1\.00/);
  assert.match(d, /Ingest: 384D SQL/);
});

test("paperData carries Codex-verified NB16-NB18 metrics, exact cohort count, and all 6 disclosures", () => {
  const dataSrc = readUtf8("data/paperData.ts");
  for (const val of [
    "239.451",
    "239,451",
    "0.3318",
    "0.3802",
    "0.3903",
    "0.3945",
    "0.3290",
    "0.2175",
    "0.2763",
    "0.8276",
    "0.8610",
    "0.9685",
    "0.9825",
    "0.0608",
    "0.0921",
    "0.0493",
    "0.0793",
    "Conditional GO",
    "semi-supervised box-guided",
    "NB17–NB18",
    "0.3750",
    "num: \"06\"",
    "fibrothorax",
  ]) {
    assert.ok(dataSrc.includes(val), `Missing verified value/disclosure: ${val}`);
  }
  assert.doesNotMatch(dataSrc, /240[.,]000\+/);
  assert.doesNotMatch(dataSrc, /FPN-64 \(NB16–NB18\)/);
  assert.equal(/1\.0000\s*TB/i.test(dataSrc), false, "Must not retain unverified 1.0000 TB AUROC claim");
  for (const token of ["0.90", "23.6%", "41/174", "n = 16", "reused holdout", "tái kiểm tra tập holdout", "universal clinical calibration", "hiệu chuẩn lâm sàng phổ quát"]) {
    assert.ok(dataSrc.toLowerCase().includes(token.toLowerCase()), `Missing disclosure token: ${token}`);
  }
});

test("all referenced paper figures, demo radiographs, and 16 pathology plates exist on disk", () => {
  const combined = `${readUtf8("page.tsx")}\n${readUtf8("data/paperData.ts")}\n${readUtf8("components/PaperDiagrams.tsx")}`;
  const assetMatches = combined.match(/\/(?:paper-figures|demo_samples|pathology-plates)\/[A-Za-z0-9_.-]+/g) || [];
  const uniqueAssets = [...new Set(assetMatches)];
  assert.ok(uniqueAssets.length >= 24, `Expected >= 24 unique assets, got ${uniqueAssets.length}`);
  for (const relUrl of uniqueAssets) {
    const fullPath = path.join(PUBLIC_DIR, relUrl.replace(/^\//, ""));
    assert.equal(fs.existsSync(fullPath), true, `Missing public asset: ${relUrl}`);
    assert.ok(fs.statSync(fullPath).size > 1000, `Asset looks empty: ${relUrl}`);
  }
});

test("arXiv /report contains zero emoji icons and accessible focus-managed lightbox", () => {
  const lightboxSrc = readUtf8("components/PaperFigureLightbox.tsx");
  assert.match(lightboxSrc, /role="dialog"/);
  assert.match(lightboxSrc, /aria-modal="true"/);
  assert.match(lightboxSrc, /Escape/);
  assert.match(lightboxSrc, /triggerRef\.current\?\.focus\(\)/);
  assert.match(lightboxSrc, /closeRef\.current\?\.focus\(\)/);
  assert.match(lightboxSrc, /min-w-\[680px\]/);
  const emojiRe = /[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/u;
  for (const rel of ["page.tsx", "data/paperData.ts", "components/PaperDiagrams.tsx", "components/PaperFigureLightbox.tsx"]) {
    assert.equal(emojiRe.test(readUtf8(rel)), false, `Unexpected emoji in ${rel}`);
  }
});
