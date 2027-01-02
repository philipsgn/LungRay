const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const ts = require("typescript");
require.extensions[".ts"] = (module, filename) => module._compile(ts.transpileModule(fs.readFileSync(filename,"utf8"), {
  compilerOptions:{module:ts.ModuleKind.CommonJS,target:ts.ScriptTarget.ES2022}
}).outputText,filename);
const { deriveCaseCapabilities, hasCurrentReview } = require("../app/lib/casePolicy.ts");
const { countDetectedFindings } = require("../app/lib/pacsUtils.ts");
const api = require("../app/lib/api.ts");
const safe = { safety:{decision:"ACCEPT",is_safe:true}, report:{is_blocked:false,status:"GENERATED"}, head_a_prediction:{Effusion:.9} };
const input = {prediction:safe,busy:false,inLungRatio:.8,auditPass:true,maskWarning:"",noActivation:false};

test("One report policy locks signoff/export at unsafe, low, missing and invalid XAI states",()=>{
  assert.equal(deriveCaseCapabilities(input).canSignOff,true);
  for(const patch of [{busy:true},{inLungRatio:.7999},{inLungRatio:null},{inLungRatio:NaN},{inLungRatio:1.01},
    {auditPass:null},{auditPass:false},{maskWarning:"Morphology fallback"},{noActivation:true},
    {prediction:null},{prediction:{...safe,report:{is_blocked:true,status:"BLOCKED"}}},
    {prediction:{...safe,report:{is_blocked:false}}},
    {prediction:{...safe,report:{is_blocked:false,status:"PENDING"}}},
    {prediction:{...safe,safety:{decision:"REJECT",is_safe:false}}},{prediction:{...safe,safety:undefined}}]) {
    const c=deriveCaseCapabilities({...input,...patch});
    assert.equal(c.canSignOff,false);assert.equal(c.canExport,false);assert.equal(c.canShowImpression,false);
  }
});
test("XAI withholding leaves educational references available without relabeling the case OOD",()=>{
  const c=deriveCaseCapabilities({...input,inLungRatio:.23,auditPass:false});
  assert.equal(c.caseSafe,true);assert.equal(c.canQueryReferences,true);assert.equal(c.reason,"low_energy");
  assert.equal(deriveCaseCapabilities({...input,prediction:{...safe,inference_source:"unavailable"}}).canQueryReferences,false);
  assert.equal(deriveCaseCapabilities({...input,inLungRatio:.9,auditPass:false}).reason,"unverified_xai");
});
test("Demo review validity requires the current report revision; legacy timestamps do not suffice",()=>{
  assert.equal(hasCurrentReview(3,3,"stamp"),true);
  for(const args of [[undefined,undefined,"stamp"],[3,2,"stamp"],[3,null,"stamp"],[3,3,null],[-1,-1,"stamp"]]) {
    assert.equal(hasCurrentReview(...args),false);
  }
});
test("Unknown/unavailable case safety cannot produce a false positive findings badge",()=>{
  assert.equal(countDetectedFindings(safe,{}),1);
  for(const prediction of [{...safe,safety:undefined},{...safe,safety:{decision:"ACCEPT"}},
    {...safe,safety:{decision:"ACCEPT",is_safe:false}},{...safe,inference_source:"unavailable"}]) {
    assert.equal(countDetectedFindings(prediction,{}),0);
  }
});
test("Caller cancellation propagates without offline fallback, including an already-aborted signal",async()=>{
  const original=global.fetch;
  try {
    const calls=[signal=>api.predictImage({},"standard",true,true,signal),
      signal=>api.explainImage({},"head_a",0,true,"Effusion","standard",signal),
      signal=>api.queryClinicalRag({question:"test",is_safe:true},signal)];
    for(const call of calls) {
      const canceled=new AbortController();canceled.abort();
      global.fetch=()=>assert.fail("pre-canceled calls must not submit a request");
      await assert.rejects(call(canceled.signal),{name:"AbortError"});
      const running=new AbortController();let submitted=0;
      global.fetch=(_url,options)=>{submitted++;return new Promise((_resolve,reject)=>{
        options.signal.addEventListener("abort",()=>reject(new DOMException("canceled","AbortError")),{once:true});
      });};
      const pending=call(running.signal);running.abort();
      await assert.rejects(pending,{name:"AbortError"});assert.equal(submitted,1);
    }
  } finally {global.fetch=original;}
});
test("Changing the study during the health probe never submits the stale prediction",async()=>{
  const src=fs.readFileSync(require.resolve("../app/hooks/usePacsController.ts"),"utf8");
  const tree=ts.createSourceFile("controller.ts",src,ts.ScriptTarget.Latest,true);
  let initializer;function walk(n){if(ts.isVariableDeclaration(n)&&n.name.getText(tree)==="handleAnalyze") initializer=n.initializer.getText(tree);ts.forEachChild(n,walk);}walk(tree);
  const caseVersion={current:4};let submitted=0;
  const context={exports:{},file:{name:"old.png"},previewUrl:"blob:old",selectedModel:"standard",availableModels:["standard"],
    AbortController,analysisRequest:{current:null},privacyReceiptRef:{current:null},caseVersion,checkBackendHealth:async()=>{caseVersion.current++;},predictImage:()=>{submitted++;},
    cancelRequests(){},resetPanels(){},reviseReport(){},selectHistory(){}};
  for(const name of ["setError","setPrediction","setHeatmapUrl","setNoActivation","setMaskWarning","setContourUrl","setInLungRatio","setExplanationAuditPass","setSignedOffAt","setLoading","setConnected","setPrivacySummary","setPrivacyState"]) context[name]=()=>{};
  vm.runInNewContext(ts.transpileModule(`exports.run=${initializer}`,{compilerOptions:{target:ts.ScriptTarget.ES2022}}).outputText,context);
  await context.exports.run();assert.equal(submitted,0);
});


test("Caller cancellation remains connected after headers while response JSON is pending",async()=>{
  const original=global.fetch;const caller=new AbortController();let bodyStarted=false;
  try {
    global.fetch=async(_url,options)=>({ok:true,json:()=>new Promise((_resolve,reject)=>{
      bodyStarted=true;options.signal.addEventListener("abort",()=>reject(new DOMException("aborted body","AbortError")),{once:true});
    })});
    const pending=api.queryClinicalRag({question:"reference",is_safe:true},caller.signal);
    await new Promise(resolve=>setImmediate(resolve));assert.equal(bodyStarted,true);
    caller.abort();await assert.rejects(pending,{name:"AbortError"});
  } finally {global.fetch=original;}
});
