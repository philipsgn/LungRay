const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const ts = require("typescript");

// Handler-level tests; actual layout and CTR pointer interaction require browser E2E.
function render(file, props, overrides = {}) {
  const updates = [];
  const compiled = ts.transpileModule(fs.readFileSync(path.join(__dirname,"../app/components",file),"utf8"), {
    compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX },
  }).outputText;
  const exports = {};
  const fakeReact = {
    useState(initial) { return [file === "PacsHeader.tsx" && overrides.openSettings ? true : initial, value => updates.push(value)]; },
    useRef(initial) { return { current: initial }; },
    useCallback(fn) { return fn; }, useEffect() {},
  };
  vm.runInNewContext(compiled, { exports, require(name) {
    if (name === "react") return fakeReact;
    if (name === "../lib/locale") return { useLocale: () => ({ locale:"en",setLocale(){},tr:(_vi,en)=>en }) };
    if (name === "next/image") return { default: () => null };
    if (name === "../lib/pacsUtils") return { installPopoverDismissal(){}, resolveDiseaseThreshold(){return .5;} };
    if (name === "./DiagnosisDashboard") return { NIH_14_DISEASES:Array.from({length:14},(_,index)=>({id:`Finding${index}`,name:`Finding ${index}`})), NIH_THRESHOLDS:{} };
    return require(name);
  }, AbortController, File, Response, Blob, URL, ...overrides });
  return { node: exports.default(props), updates };
}
function findAll(node, predicate, found = []) {
  if (!node || typeof node !== "object") return found;
  if (Array.isArray(node)) { node.forEach(child => findAll(child,predicate,found)); return found; }
  if (predicate(node)) found.push(node);
  findAll(node.props?.children,predicate,found);
  return found;
}
function text(node) {
  if (node == null || typeof node === "boolean") return "";
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(text).join("");
  return text(node.props?.children);
}

test("Disabled upload drop cannot replace the active study", () => {
  const files=[];
  const {node}=render("UploadDropzone.tsx",{disabled:true,onFileSelect:file=>files.push(file)});
  const drop=findAll(node,n=>typeof n.props?.onDrop==="function")[0];
  drop.props.onDrop({preventDefault(){},dataTransfer:{files:[new File(["fixture"],"study.dcm")]}});
  assert.equal(files.length,0);
});

test("File selection remains keyboard reachable and communicates deidentified-only scope", () => {
  for (const hasFile of [false,true]) {
    const {node}=render("UploadDropzone.tsx",{hasFile,onFileSelect(){}});
    const input=findAll(node,n=>n.type==="input"&&n.props.type==="file")[0];
    assert.match(input.props.className,/sr-only/);
    assert.doesNotMatch(input.props.className,/\bhidden\b/);
    assert.match(input.props["aria-label"],/de-identified/);
    assert.match(text(node),/de-identified images only/);
  }
});

test("Late sample response cannot replace a newer manually selected file", async () => {
  let release;
  let requestedSignal;
  const selected=[];
  const {node,updates}=render("UploadDropzone.tsx",{onFileSelect:file=>selected.push(file.name)}, {
    fetch(_url,options){requestedSignal=options.signal;return new Promise(resolve=>{release=resolve;});},
  });
  const sample=findAll(node,n=>n.type==="button"&&text(n).includes("Normal Control"))[0];
  const pending=sample.props.onClick();
  const input=findAll(node,n=>n.type==="input"&&n.props.type==="file")[0];
  const fresh=new File(["fixture"],"new-study.dcm",{type:"application/dicom"});
  input.props.onChange({target:{files:[fresh],value:"new-study.dcm"}});
  assert.equal(requestedSignal.aborted,true);
  release(new Response(new Blob(["old image"]),{status:200}));
  await pending;
  assert.deepEqual(selected,["new-study.dcm"]);
  assert.ok(!updates.some(value=>typeof value==="string"&&value.includes("Unable to load")));
});

test("Header uses backend model label so ungated previews are not relabelled AG", () => {
  const {node}=render("PacsHeader.tsx", {
    selectedModel:"convnext_tiny",availableModels:["standard","convnext_tiny"],
    modelLabels:{convnext_tiny:"ConvNeXt-Tiny 512 (uncalibrated preview)"},
    onSelectModel(){},failsafeEnabled:true,onToggleFailsafe(){},ttaEnabled:true,onToggleTta(){},connected:true,disabled:false,
  }, {openSettings:true});
  const modelButtons=findAll(node,n=>n.type==="button"&&/ConvNeXt|DenseNet/.test(n.props.title||""));
  assert.equal(modelButtons.length,2);
  assert.equal(text(modelButtons[1]),"ConvNeXt-Tiny 512 (uncalibrated preview)");
});

test("Viewport inspector disables all XAI targets for rejected or unknown safety", () => {
  for (const safety of [{decision:"REJECT",is_safe:false},undefined]) {
    const {node}=render("ViewportControlDock.tsx", {
      hasFile:true,prediction:{safety,head_a_prediction:{},head_b_tb_screening:{},head_c_covidx:{},inference_time_ms:1},
      loading:false,isExplaining:false,findingsCount:0,selectedHead:"head_a",selectedClass:0,
      alpha:45,viewMode:"both",wlPreset:"default",brightness:100,contrast:100,zoom:1,
    });
    const targets=findAll(node,n=>n.type==="button"&&/^(TB|COVID-19|Finding \d+)$/.test(text(n).replace(/0%$/, "")));
    assert.equal(targets.length,16);
    assert.ok(targets.every(button=>button.props.disabled));
    const scopes=findAll(node,n=>n.type==="button"&&/^(Masked|Full Frame)$/.test(text(n)));
    assert.equal(scopes.length,2);
    assert.ok(scopes.every(button=>button.props.disabled));
  }
});
