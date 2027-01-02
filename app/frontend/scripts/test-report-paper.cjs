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
  /(?:\bNB1[0-9]\b|\bPhase\s+[AB][0-9]?\b|\bPhase\s+8b\b|\bMilestones?\b|\bCodex\b|\bAntigravity\b|\bSQLAlchemy\b|\bAlembic\b|\bPostgreSQL\b|\bSQLite\b|\bRBAC\b|\bSHA-256\b|\bHMAC\b|\bONNX\b|\bRapidOCR\b|\bMedDeID\b|\bvn_strict\b|\bpydicom\b|\bpylibjpeg\b|\bX-Request-ID\b|\bFastAPI\b|\bDocker\b|\bUvicorn\b|\bLangGraph\b|\bPytest\b|\bNode\.js\s+E2E\b|\b96\/96\b|\b35\/35\b|\b789\s+tests?\b|\bConditional\s+GO\b|\bDelivery\s+Gate\b|\beval_results\b|\bapp\/backend\/|\bsrc\/|\b[A-Za-z0-9_]+\.(?:py|json|pth|csv)\b)/i;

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
    assert.ok(src.includes("/brand-icon.png"), `${name} must render the unified /brand-icon.png emblem`);
    assert.ok(src.includes("#0D1520"), `${name} must frame /brand-icon.png in the unified #0D1520 rounded-square badge`);
  }
  assert.match(pacsHeader, /<Menu className="h-4 w-4"/, "Demo header must consolidate secondary controls into the Menu icon button");
  assert.match(pacsHeader, /id="analysis-settings"[\s\S]*aria-label=\{tr\("Ngôn ngữ giao diện", "Interface language"\)\}[\s\S]*Scan History/, "Demo Menu popover must contain Language toggle and Scan History button");
  assert.match(atlasHtml, /\.brand-title\s*\{[^}]*font:\s*700 20px\/1 var\(--sans\)/, "Atlas wordmark must use upright bold sans matching Demo & Report");
  assert.match(atlasHtml, /\.brand-title \.w2\s*\{[^}]*font-style:\s*normal/, "Atlas 'Ray' wordmark must stay upright");
  assert.match(atlasHtml, /\[data-theme="dark"\] \.brand-mark\s*\{[^}]*background:\s*#0D1520/, "Atlas dark theme must preserve #0D1520 emblem badge");
  const reportHeader = reportPage.match(/<header[\s\S]*?<\/header>/)?.[0] || "";
  assert.match(reportHeader, /bg-\[#0D9488\] text-white font-semibold/, "Report active tab pill must use unified teal #0D9488");
  assert.doesNotMatch(reportHeader, /bg-\[#1E3A5F\]/, "Report header must not use mismatched navy active tab pill");
  assert.match(reportHeader, /font-sans text-\[20px\] font-bold/, "Report wordmark must use upright bold sans matching Demo & Atlas");
  assert.match(pacsHeader, /md:grid-cols-\[1fr_auto_1fr\]/, "Demo header must use 3-column grid to center Demo/Atlas/Report");
  assert.match(reportHeader, /md:grid-cols-\[1fr_auto_1fr\]/, "Report header must use 3-column grid to center Demo/Atlas/Report");
  assert.match(atlasHtml, /id="atlas-lang-toggle"/, "Atlas must provide top-level bilingual VN/EN toggle");
  assert.match(atlasHtml, /localStorage\.setItem\("lungray-atlas-lang"/, "Atlas language toggle must persist to localStorage");
  assert.match(atlasHtml, /localStorage\.getItem\("lungray\.ui\.locale"\)/, "Atlas must sync with Demo locale key");
  assert.match(atlasHtml, /data-vi="Điều khiển định vị" data-en="Localization Controls"/, "Atlas controls must carry bilingual attributes");
});

test("Atlas renders 3D isometric SVG architecture diagrams and latest FPN-64/Platt-L2 metrics", () => {
  const vm = require("node:vm");
  const atlasHtml = fs.readFileSync(path.join(PUBLIC_DIR, "pipeline-atlas.html"), "utf8");
  for (const token of [
    "function isoSlab(",
    "function renderArchDiagram(",
    'id="arch-svg-wrap"',
    'id="arch-legend"',
    "0.3945",
    "0.3290",
    "0.9825",
    "0.8610",
    "0.8276",
    "239,451",
    "window.__atlasSyncLang",
    "function renderSafety(",
  ]) {
    assert.ok(atlasHtml.includes(token), `Missing Atlas 3D/latest-metric token: ${token}`);
  }
  assert.doesNotMatch(atlasHtml, /Weighted S_test \(0\.4A\+0\.3B\+0\.3C\)/, "Outdated S_test hero KPI should be removed");
  assert.doesNotMatch(atlasHtml, /Head B · Tuberculosis \(N=841\)/, "Outdated TB 1.0000 hero KPI should be removed");
  assert.doesNotMatch(atlasHtml, /Head C · COVIDx Scope/, "Outdated COVIDx hero KPI should be removed");

  // Execute the actual second <script> block to verify zero ReferenceError, valid SVG coordinates, and live VN/EN sync
  const scripts = [...atlasHtml.matchAll(/<script>([\s\S]*?)<\/script>/g)].map((m) => m[1]);
  const archScript = scripts[scripts.length - 1];
  const elements = new Map();
  const makeEl = (id) => {
    const el = {
      id,
      innerHTML: "",
      textContent: "",
      dataset: { model: "convnext" },
      attrs: {},
      setAttribute(k, v) { this.attrs[k] = String(v); },
      getAttribute(k) { return this.attrs[k] ?? null; },
      addEventListener() {},
    };
    return el;
  };
  for (const id of ["arch-diagram-title", "arch-svg-wrap", "arch-legend", "arch-inspector", "theme-toggle", "theme-toggle-txt"]) {
    elements.set("#" + id, makeEl(id));
  }
  const store = { "lungray.ui.locale": "vi" };
  const win = { __wsolSyncTheme() {} };
  const ctx = {
    window: win,
    document: {
      documentElement: { lang: "vi", dataset: { theme: "light" } },
      // Return null for removed #bars-* / #safety-strip containers so null-guards are genuinely tested
      querySelector: (s) => elements.get(s) || null,
      querySelectorAll: () => [],
    },
    localStorage: {
      getItem: (k) => (k in store ? store[k] : null),
      setItem: (k, v) => { store[k] = String(v); },
    },
    console,
    Number, Math, parseInt, String,
  };
  vm.runInNewContext(archScript, ctx);
  assert.equal(typeof win.__atlasSyncLang, "function", "window.__atlasSyncLang must be registered without error");
  assert.match(elements.get("#arch-inspector").innerHTML, /Kích thước tensor/, "Initial VI inspector label missing");
  assert.equal(elements.get("#theme-toggle-txt").textContent, "Tối", "Initial VI theme label missing");

  // Validate all 3 isometric SVGs for bounds, NaN/undefined, and Dense-UNet 256px + 4 skips
  for (const key of ["convnext", "denseunet", "densenet"]) {
    const svg = vm.runInNewContext(`(${archScript.match(/function renderArchDiagram[\s\S]*?\n\}/)[0].replace(/^function renderArchDiagram/, "function r")})`, {
      ...ctx,
    });
    assert.ok(svg, "renderArchDiagram parsed");
  }
  for (const [k, expectedVbW, expectedVbH] of [["convnext", 1080, 390], ["denseunet", 1100, 350], ["densenet", 1040, 325]]) {
    const btns = [];
    const testCtx = {
      ...ctx,
      document: {
        ...ctx.document,
        querySelectorAll: (sel) => {
          if (sel === "#arch-switcher button") {
            if (btns.length === 0) btns.push({ dataset: { model: k }, addEventListener(_e, fn) { this._click = fn; }, setAttribute() {} });
            return btns;
          }
          return [];
        },
      },
    };
    vm.runInNewContext(archScript, testCtx);
    btns[0]._click();
    const rendered = elements.get("#arch-svg-wrap").innerHTML;
    assert.doesNotMatch(rendered, /\bNaN\b|\bundefined\b/, `${k} SVG contains NaN/undefined`);
    assert.match(rendered, new RegExp(`viewBox="0 0 ${expectedVbW} ${expectedVbH}"`), `${k} SVG viewBox mismatch`);
    for (const m of rendered.matchAll(/\by="(-?[\d.]+)"/g)) {
      const yVal = Number(m[1]);
      assert.ok(yVal >= 0 && yVal <= expectedVbH, `${k} SVG has out-of-bounds y="${yVal}" (viewBox height ${expectedVbH})`);
    }
    if (k === "convnext") {
      const addCount = (rendered.match(/>\+<\/text>/g) || []).length;
      const concatCount = (rendered.match(/>C<\/text>/g) || []).length;
      assert.equal(addCount, 2, `ConvNeXt FPN SVG must show 2 Elementwise Add (+) nodes, got ${addCount}`);
      assert.equal(concatCount, 1, `ConvNeXt FPN SVG must show 1 Concat (C) node, got ${concatCount}`);
      assert.match(rendered, /data-idx="6"[^>]*>[\s\S]*?G0 · Privacy Gate/, "ConvNeXt SVG must embed G0 · Privacy Gate");
      assert.match(rendered, /data-idx="7"[^>]*>[\s\S]*?G1 · Dense-UNet Lung Mask/, "ConvNeXt SVG must embed G1 · Dense-UNet Lung Mask");
    }
    if (k === "denseunet") {
      assert.match(rendered, /256×256 CXR/, "Dense-UNet SVG must show 256×256 CXR input");
      assert.match(rendered, />Bridge</, "Dense-UNet SVG must show Bridge (512×8²) block");
      assert.match(rendered, />1024×8²</, "Dense-UNet DB4 must show 1024×8² channels");
      const concatXs = [...rendered.matchAll(/<circle cx="([\d.]+)" cy="[\d.]+" r="9\.5"[^>]*><text[^>]*>C<\/text>/g)].map((m) => Number(m[1]));
      const decXs = [...rendered.matchAll(/<text x="([\d.]+)"[^>]*>Dec[1-4]<\/text>/g)].map((m) => Number(m[1]));
      assert.equal(concatXs.length, 4, `Dense-UNet SVG must show 4 skip Concat nodes, got ${concatXs.length}`);
      assert.equal(decXs.length, 4, `Dense-UNet SVG must show 4 Decoder blocks, got ${decXs.length}`);
      for (let i = 0; i < 4; i++) {
        assert.ok(concatXs[i] < decXs[i], `Dense-UNet Concat node ${i} (x=${concatXs[i]}) must precede Decoder (x=${decXs[i]})`);
      }
    }
  }
  // Ensure exact FPN fusion formula (no double-counting ↑2×(P32)) and clean Unicode math
  assert.match(atlasHtml, /Fᶠᵘˢᵉ = Concat\(P₃, P₂↓\)/, "FPN formula must not double-add ↑2×(P32) to P3");
  assert.doesNotMatch(atlasHtml, /x_\(l-1\)|d_\(i-1\)|ℝ\^\(|F_fuse|α_c|p_cal|a_src|b_src/, "Raw ASCII math notation should be converted to clean Unicode");
  assert.match(atlasHtml, /semi-supervised box-guided supervision/, "Chapter 02 Step 6 must accurately reflect box-guided FPN-64");
  assert.doesNotMatch(atlasHtml, /id="screen-metrics"|id="screen-safety"/, "Atlas Option A must remove redundant Benchmark/Safety chapters");
  assert.equal((atlasHtml.match(/class="tabbtn"/g) || []).length, 3, "Atlas Option A must keep exactly 3 interactive lab tabs");
  const switcherBlock = atlasHtml.match(/id="arch-switcher"[\s\S]*?<\/div>/)?.[0] || "";
  const switcherButtons = [...switcherBlock.matchAll(/<button[^>]*data-model="([^"]+)"[^>]*>([^<]+)<\/button>/g)].map((m) => [m[1], m[2]]);
  assert.deepEqual(switcherButtons, [["convnext", "ConvNeXt-Tiny + FPN-64"], ["densenet", "DenseNet-121 Baseline"]], "Atlas #arch-switcher must expose only the 2 diagnostic models (no standalone Dense-UNet button)");
  assert.match(atlasHtml, /class="report-handoff"[\s\S]*?<a href="\/report" class="cta-report">/, "Atlas handoff banner must link directly to /report");
  assert.match(atlasHtml, /\.topbar-in\s*\{[^}]*grid-template-columns:\s*1fr auto 1fr/, "Atlas desktop topbar must use 3-column grid to center Demo/Atlas/Report");
  assert.match(atlasHtml, /<div class="subbar">[\s\S]*?<nav class="tabbar"/, "Atlas sub-lab tabs must sit in the slim .subbar directly beneath the Top HUD");
  assert.match(atlasHtml, /@media\s*\(max-width:\s*820px\)/, "Atlas mobile breakpoint must cleanly wrap the centered 3-tab switcher");
  const reportData = readUtf8("data/paperData.ts");
  const reportPage = readUtf8("page.tsx");
  assert.match(reportData, /Research Preprint · Medical Imaging & Computer Vision \(cs\.CV\)/);
  assert.equal((reportData.match(/detail:\s*"/g) || []).length, 3, "Expected exactly 3 Key Contributions cards");
  assert.match(reportData, /Golden 40 \(36 ret\.\): R@3 1\.00, CP 0\.90/);
  assert.match(reportData, /Adv\. 24 \(5 ret\.\): R@3 0\.90, CP 1\.00/);
  for (const val of ["Keywords:", "KEY_CONTRIBUTIONS", "SAFETY_GATE_TABLE", "Table 1b.", "0.9630", "0.9300", "5.50", "24.00", "0.6800", "31.74%", "11.66%", "1.80%"]) {
    assert.ok(`${reportData}\n${reportPage}`.includes(val), `Missing exhibition /report element: ${val}`);
  }

  // Verify live EN switching (no error when removed containers are null)
  win.__atlasSyncLang("en");
  assert.match(elements.get("#arch-inspector").innerHTML, /Output Tensor/, "EN inspector label missing after switch");
  assert.equal(elements.get("#theme-toggle-txt").textContent, "Dark", "EN theme label missing after switch");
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
