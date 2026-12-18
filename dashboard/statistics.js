"use strict";
// Browser worker, also imported by the offline Node tests. No numbers come from the chart.
const DRAWS = 10000, SEED = 365, DENSE = 493961216, WINDOW_COUNT = 146;
const STATIC = ["fixed_rule","uniform_prune","uniform_svd"];
const METHODS = ["hybrid","prune","svd",...STATIC,"random"];
const average = values => values.reduce((a,b)=>a+b,0) / values.length;
const closeTo = (a,b) => Math.abs(a-b) <= 1e-8 * Math.max(1, Math.abs(a), Math.abs(b));

function describe(values) {
  const mean=average(values);
  return {mean,min:Math.min(...values),max:Math.max(...values),n:values.length,
    sd:values.length>1 ? Math.sqrt(values.reduce((s,x)=>s+(x-mean)**2,0)/(values.length-1)) : null};
}

// Mulberry32, reset for each block length and contrast so all metrics share draws.
function generator(seed) {
  return () => {
    seed=(seed+0x6D2B79F5)|0;
    let t=Math.imul(seed^(seed>>>15),1|seed);
    t ^= t+Math.imul(t^(t>>>7),61|t);
    return ((t^(t>>>14))>>>0)/4294967296;
  };
}
function percentile(sorted,p) {
  const f=(sorted.length-1)*p, low=Math.floor(f);
  return sorted[low]+(sorted[Math.ceil(f)]-sorted[low])*(f-low);
}
function bootstrap(delta,b) {
  const n=delta.length, rand=generator(SEED), samples=new Float64Array(DRAWS);
  // Precompute circular sums, including the truncated last block of every draw.
  const sums=len=>delta.map((_,i)=>{
    let s=0;
    for(let j=0;j<len;j++)s+=delta[(i+j)%n];
    return s;
  });
  const full=sums(b), tail=sums(n%b);
  for(let i=0;i<DRAWS;i++){
    let total=0;
    for(let j=0;j<n;j+=b)total+=(j+b<=n?full:tail)[Math.floor(rand()*n)];
    samples[i]=total/n;
  }
  samples.sort();
  return {block:b, delta:average(delta), low:percentile(samples,.025),
    high:percentile(samples,.975), se:describe(samples).sd};
}

function hasProtocol(t) {
  return t.context_len===2048 && t.n_windows===WINDOW_COUNT && t.n_tokens===WINDOW_COUNT*2047
    && ["window_kl","window_nll","window_dense_nll","window_tokens"].every(k=>
      Array.isArray(t[k]) && t[k].length===WINDOW_COUNT && t[k].every(Number.isFinite))
    && t.window_tokens.every(n=>n===2047)
    && closeTo(average(t.window_kl),t.kl) && closeTo(average(t.window_nll),Math.log(t.ppl));
}

function residual(row) {
  const anchor=Math.floor((1-row.target)*DENSE);
  if(!Number.isInteger(row.whole_model_cost) || !Number.isFinite(row.whole_model_realized)
      || !closeTo(1-row.whole_model_cost/DENSE,row.whole_model_realized))return null;
  return row.whole_model_cost-anchor;
}

function contrast(h,c,report) {
  const a=h.test,b=c.test;
  const pair={arm:c.arm,target:h.target,seed:h.seed,referenceSeed:c.seed,
      residualMacs:[residual(h),residual(c)]};
  pair.inMargin=pair.residualMacs.every(x=>x!==null && Math.abs(x)<=Math.round(.0005*DENSE));
  if(!report.build_hash || !hasProtocol(a) || !hasProtocol(b))
    return {...pair,reason:"Missing build or inconsistent 146 × 2,048 test windows"};
  if(!a.window_dense_nll.every((v,i)=>closeTo(v,b.window_dense_nll[i])))
    return {...pair,reason:"Dense reference windows differ"};
  for(const [metric,k] of [["kl","window_kl"],["logPpl","window_nll"]]){
    const d=a[k].map((v,i)=>v-b[k][i]);
    pair[metric]=[bootstrap(d,10),bootstrap(d,5)];
  }
  return pair;
}

function analyse(report) {
  if(!Array.isArray(report.rows)||!report.rows.length||report.rows.length>45)
    throw Error("Choose a single Qwen2.5-0.5B grid summary with 1–45 rows.");
  const groups=[],pairs=[],seen=new Set(),cells=[],excluded=[];
  for(const key of ['build_hash','search_hash','eval_hash']){
    const hashes=new Set([report[key],...report.rows.map(r=>r[key])].filter(Boolean));
    if(hashes.size>1)throw Error("The report mixes builds or protocols. Analyze one grid at a time.");
  }
  for(const r of report.rows){
    const id=[r.arm,r.target,r.seed].join("/");
    if(!METHODS.includes(r.arm)||![.1,.2,.3].includes(r.target)
        ||!(STATIC.includes(r.arm)?[0]:[0,1,2]).includes(r.seed)||seen.has(id))
      throw Error("Unexpected or duplicate grid cell. Check the methods, targets and seeds.");
    seen.add(id);
    if((r.status && r.status!=="done") || !Number.isFinite(r.test?.kl)||!Number.isFinite(r.test?.ppl)||r.test.ppl<=0){
      excluded.push(id);
      continue;
    }
    cells.push(r);
  }
  if(!cells.length)throw Error("No completed cells with held-out test KL and perplexity.");
  for(const target of [.1,.2,.3]){
    const rows=cells.filter(r=>r.target===target);
    const byArm=arm=>rows.filter(r=>r.arm===arm).sort((a,b)=>a.seed-b.seed);
    const hybrid=byArm("hybrid");
    for(const arm of METHODS){
      const records=byArm(arm);
      if(!records.length)continue;
      const group={arm,target,seeds:records.map(r=>r.seed),expected:STATIC.includes(arm)?1:3,
        kl:describe(records.map(r=>r.test.kl)),ppl:describe(records.map(r=>r.test.ppl))};
      groups.push(group);
      if(arm==="hybrid")continue;
      const compared=[];
      for(const h of hybrid){
        const c=records.find(r=>STATIC.includes(arm)||r.seed===h.seed);
        if(c){
          const pair=contrast(h,c,report);
          pairs.push(pair);
          if(pair.kl)compared.push(pair);
        }
      }
      if(compared.length===3)group.seedMeanDelta=average(compared.map(p=>p.kl[0].delta));
    }
  }
  return {build:report.build_hash,commit:report.provenance?.commit,job:report.job,partial:report.partial,
    groups,pairs,excluded,
    bootstrap:{draws:DRAWS,seed:SEED,generator:"Mulberry32",blocks:[10,5],
      estimand:"Hybrid minus comparator, paired per window, KL and log perplexity",
      interval:"95% percentile, circular moving blocks, linearly interpolated quantiles",
      marginMacs:Math.round(.0005*DENSE)}};
}

if(typeof module!=="undefined") module.exports={analyse,bootstrap,describe,generator};
else self.onmessage=event=>{
  try {self.postMessage({result:analyse(event.data)});}
  catch(e){self.postMessage({error:e.message});}
};
