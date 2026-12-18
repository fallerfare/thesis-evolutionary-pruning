"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const fs = require("node:fs");

test("Run history shows safe actions and sends generation totals to PC 1", async () => {
  const elements = {
    "meta[name=session]": {content:"test"},
    "#dialogBody": {addEventListener(){}, querySelectorAll(){return [];}},
    "#modal": {open:true, addEventListener(){}},
    "#newTotal": {value:"20"}, "#newevery": {value:"5"}, "#newbatch": {value:"2"}
  };
  const calls = [];
  const context = vm.createContext({
    document:{querySelector:s=>elements[s], querySelectorAll:()=>[], addEventListener(){}},
    window:{addEventListener(){}}, fetch:()=>new Promise(()=>{}),
    clearTimeout, calls, structuredClone
  });
  const run = source => vm.runInContext(source,context);
  for(const file of ["lab","app"])run(fs.readFileSync(require.resolve("../dashboard/"+file+".js"),"utf8"));
  run(`
    hosts=[{ip:"10.10.33.198"},{ip:"10.10.33.87"}];
    const trial={kind:"trial",state:"completed",checkpointing:true,resumable:true,
      checkpoint:{generation:10},id:"1234567890-abcdef00",
      options:{generations:10,target:20,seed:0,batch:4,every:10}};
    jobs=[trial];
    api=async(op,data)=>calls.push({op,...data});
    detail=loading=notice=()=>{};
  `);
  assert.match(run("checkpointPanel(trial)"), /Extend trial/);
  assert.match(run("checkpointPanel({...trial,state:'running'})"), /Pause safely/);
  assert.match(run("checkpointPanel({...trial,state:'paused'})"), /Resume from checkpoint/);
  assert.doesNotMatch(run("checkpointPanel({...trial,checkpointing:false})"), /data-do="resume"/);
  assert.match(run("matrixPage()"), /planevery/);
  await run("dispatch('resume',{dataset:trial})");
  assert.match(elements["#dialogBody"].innerHTML,/id="newTotal"[^>]*value="20"/);
  await run("dispatch('apply-resume',{dataset:trial})");
  assert.deepEqual(JSON.parse(JSON.stringify(calls)),[
    {op:"resume",id:"1234567890-abcdef00",confirm:"10.10.33.198",options:{batch:2,every:5,generations:20}}
  ]);
  run(`
    render=()=>{};
    let supported=false, optimized=false;
    api=async op=>op==='inspect'?{
      checks:{network:true,environment:true,revision:true,database:true,token:true,packages:true,membership:true},
      facts:hosts.map(()=>({checkpointing:supported,optimized}))
    }:{command:'python'};
  `);
  await run("inspect()");
  assert.match(run("readiness()"), /7 of 9 passed/);
  await run("review('trial',0)");
  assert.match(elements["#dialogBody"].innerHTML,/PC 1, Laptop/);
  assert.match(elements["#dialogBody"].innerHTML,/View machines/);
  await run("review('check',0)");
  assert.match(elements["#dialogBody"].innerHTML,/Start check/);
  await run("supported=true;inspect()");
  assert.match(run("readiness()"), /8 of 9 passed/);
  await run("review('trial',0)");
  assert.match(elements["#dialogBody"].innerHTML,/Resolve Search options/);
  assert.match(run("hints('unrecognized arguments: --scheduler adaptive --no-verify-finalist')"), /runtime/);
  await run("optimized=true;inspect()");
  assert.match(run("readiness()"), /9 of 9 passed/);
  await run("review('trial',0)");
  assert.match(elements["#dialogBody"].innerHTML,/Start trial/);
});
