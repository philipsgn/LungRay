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

const FORBIDDEN_INTERNAL_RE =
  /(?:\bNB1[0-9]\b|\bPhase\s+[AB][0-9]?\b|\bPhase\s+8b\b|\bMilestones?\b|\bCodex\b|\bAntigravity\b|\bSQLAlchemy\b|\bAlembic\b|\bPostgreSQL\b|\bSQLite\b|\bRBAC\b|\bSHA-256\b|\bHMAC\b|\bX-Request-ID\b|\bFastAPI\b|\bDocker\b|\bUvicorn\b|\bLangGraph\b|\bPytest\b|\bNode\.js\s+E2E\b|\b96\/96\b|\b35\/35\b|\b789\s+tests?\b|\bConditional\s+GO\b|\bDelivery\s+Gate\b|\beval_results\b|\bapp\/backend\/|\bsrc\/|\b[A-Za-z0-9_]+\.(?:py|json|pth|csv)\b)/i;

test("arXiv /report page is pure English with arXiv structure and no obsolete slides", () => {
  const pageSrc = readUtf8("page.tsx");
  assert.doesNotMatch(pageSrc, /snap-mandatory|snap-y/);
  assert.doesNotMatch(pageSrc, /useLungRayLanguage|setLang|PaperLang/);
  assert.match(pageSrc, /lang="en"/);
  assert.match(pageSrc, /Stage1ArchitectureDiagram/);
  assert.match(pageSrc, /Stage2SafetyRagDiagram/);
  assert.match(pageSrc, /PaperFigureLightbox/);
  assert.match(pageSrc, /window\.print\(\)/);
  assert.match(pageSrc, /IntersectionObserver/);
  assert.match(pageSrc, /aria-current=/);
  assert.match(pageSrc, /Six Mandatory Scientific Disclosures/);
  for (const oldFile of ["HeroSection.tsx", "BenchmarkSection.tsx", "NavigationDots.tsx"]) {
    assert.equal(fs.existsSync(path.join(REPORT_DIR, "components", oldFile)), false, `${oldFile} should be removed`);
  }
  const vnDiacriticRe = /[ăâđêôơưàáạảãầấậẩẫằắặẳẵèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]/i;
  for (const rel of ["page.tsx", "data/paperData.ts", "components/PaperDiagrams.tsx", "components/PaperFigureLightbox.tsx"]) {
    // Allow author name "Phan Tấn Phát" and citation author "Dollár" in paperData.ts only
    const src = readUtf8(rel).replace(/Phan Tấn Phát/g, "Author").replace(/Dollár/g, "Dollar");
    assert.equal(vnDiacriticRe.test(src), false, `Unexpected Vietnamese text in English-only /report file: ${rel}`);
  }
});

test("unified 3-tab navigation (Demo, Atlas, Report) exists with exact href->label pairs", () => {
  const pacsHeader = fs.readFileSync(path.join(FRONTEND_ROOT, "app", "components", "PacsHeader.tsx"), "utf8");
  const atlasHtml = fs.readFileSync(path.join(PUBLIC_DIR, "pipeline-atlas.html"), "utf8");
  const reportPage = readUtf8("page.tsx");

  for (const [name, src] of [
    ["PacsHeader.tsx", pacsHeader],
    ["pipeline-atlas.html", atlasHtml],
    ["report/page.tsx", reportPage],
  ]) {
    assert.match(src, /<(?:a|Link)[^>]*href="\/"[^>]*>\s*(?:Demo|\{tr\("Demo",\s*"Demo"\)\})\s*<\/(?:a|Link)>/, `${name} must map '/' -> Demo`);
    assert.match(src, /<(?:a|Link)[^>]*href="\/pipeline-atlas\.html"[^>]*>\s*Atlas\s*<\/(?:a|Link)>/, `${name} must map '/pipeline-atlas.html' -> Atlas`);
    assert.match(src, /<(?:a|Link)[^>]*href="\/report"[^>]*>\s*Report\s*<\/(?:a|Link)>/, `${name} must map '/report' -> Report`);
  }
  assert.match(atlasHtml, /id="atlas-lang-toggle"/, "Atlas must provide top-level bilingual VN/EN toggle");
  assert.match(atlasHtml, /localStorage\.setItem\("lungray-atlas-lang"/, "Atlas language toggle must persist to localStorage");
  assert.match(atlasHtml, /localStorage\.getItem\("lungray-atlas-lang"/, "Atlas must restore saved language on load");
  assert.match(atlasHtml, /data-vi="Điều khiển định vị" data-en="Localization Controls"/, "Atlas controls must carry bilingual attributes");
});

test("unified bilingual typography (Be Vietnam Pro + Newsreader + JetBrains Mono) configured everywhere", () => {
  const layoutSrc = fs.readFileSync(path.join(FRONTEND_ROOT, "app", "layout.tsx"), "utf8");
  const cssSrc = fs.readFileSync(path.join(FRONTEND_ROOT, "app", "globals.css"), "utf8");
  const atlasSrc = fs.readFileSync(path.join(PUBLIC_DIR, "pipeline-atlas.html"), "utf8");

  assert.match(layoutSrc, /Be_Vietnam_Pro/);
  assert.match(layoutSrc, /Newsreader/);
  assert.match(layoutSrc, /JetBrains_Mono/);
  assert.match(layoutSrc, /"vietnamese"/);
  assert.doesNotMatch(layoutSrc, /GeistVF|localFont/);
  assert.doesNotMatch(cssSrc, /Fraunces/);
  assert.match(atlasSrc, /Be\+Vietnam\+Pro/);
  assert.match(atlasSrc, /Newsreader/);
  assert.match(atlasSrc, /JetBrains\+Mono/);
  assert.doesNotMatch(atlasSrc, /Fraunces/);
});

test("public-facing content hygiene gate: zero forbidden internal/backend tokens", () => {
  const appDir = path.join(FRONTEND_ROOT, "app");
  const targets = [
    ["public/pipeline-atlas.html", fs.readFileSync(path.join(PUBLIC_DIR, "pipeline-atlas.html"), "utf8")],
  ];
  function walk(dir) {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (/\.(?:ts|tsx|css)$/.test(entry.name)) {
        targets.push([path.relative(FRONTEND_ROOT, full), fs.readFileSync(full, "utf8")]);
      }
    }
  }
  walk(appDir);
  for (const [label, src] of targets) {
    // Exclude executable Fetch API method calls like `response.json()`
    const sanitized = src.replace(/\b(?:response|res)\.json\s*\(/g, "fetchJson(");
    const match = sanitized.match(FORBIDDEN_INTERNAL_RE);
    assert.equal(match, null, `Forbidden internal token '${match && match[0]}' leaked in ${label}`);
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

test("SVG diagrams preserve verified architecture, inequalities, operating targets, and retrieval audit", () => {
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
  assert.match(d, /384D Hybrid Dense\+Lexical/);
});

test("paperData preserves all verified metrics and all 6 scientific disclosures", () => {
  const dataSrc = readUtf8("data/paperData.ts");
  for (const val of [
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
    "semi-supervised box-guided",
    "0.3750",
    'num: "06"',
    "fibrothorax",
  ]) {
    assert.ok(dataSrc.includes(val), `Missing verified value/disclosure: ${val}`);
  }
  assert.doesNotMatch(dataSrc, /240[.,]000\+/);
  assert.equal(/1\.0000\s*TB/i.test(dataSrc), false, "Must not retain unverified 1.0000 TB AUROC claim");
  for (const token of ["0.90", "23.6%", "41/174", "n = 16", "reused holdout", "universal clinical calibration"]) {
    assert.ok(dataSrc.toLowerCase().includes(token.toLowerCase()), `Missing disclosure token: ${token}`);
  }
  const disclosureNums = dataSrc.match(/num:\s*"0[1-6]"/g) || [];
  assert.equal(disclosureNums.length, 6, `Expected exactly 6 mandatory disclosures, found ${disclosureNums.length}`);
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
