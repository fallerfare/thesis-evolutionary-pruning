"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const {analyse,bootstrap,generator} = require("../dashboard/statistics.js");

function cell(arm,seed,kl=0.2,target=.2){
  const n=146, cost=Math.floor((1-target)*493961216);
  return {arm,seed,target,whole_model_cost:cost,whole_model_realized:1-cost/493961216,
    test:{kl,ppl:Math.exp(3+kl),n_tokens:n*2047,context_len:2048,n_windows:n,
      window_kl:Array(n).fill(kl),window_nll:Array(n).fill(3+kl),
      window_tokens:Array(n).fill(2047),window_dense_nll:Array(n).fill(2)}};
}
const run=rows=>analyse({rows,build_hash:'unit-test'});
const approx=(a,b)=>assert.ok(Math.abs(a-b)<1e-11,`${a} vs ${b}`);

test('circular bootstrap agrees with direct window-by-window sampling, including the last partial block',()=>{
  const series=Array.from({length:146},(_,i)=>Math.sin(i/3)+i/29);
  for(const length of [5,10]){
    const actual=bootstrap(series,length);
    const rand=generator(365);
    const draws=Array.from({length:10000},()=>{
      let total=0,start;
      for(let j=0;j<series.length;j++){
        if(j%length===0)start=Math.floor(rand()*series.length);
        total+=series[(start+j%length)%series.length];
      }
      return total/series.length;
    }).sort((a,b)=>a-b);
    approx(actual.low,draws[249]*.025+draws[250]*.975);
    approx(actual.high,draws[9749]*.975+draws[9750]*.025);
    const mean=draws.reduce((s,x)=>s+x,0)/draws.length;
    approx(actual.se,Math.sqrt(draws.reduce((s,x)=>s+(x-mean)**2,0)/9999));
  }
});
test('static reference stays one observation; seed-matched signs and sample spread are preserved',()=>{
  const {groups,pairs}=run([cell('hybrid',0,.1),cell('hybrid',1,.2),cell('hybrid',2,.3),cell('fixed_rule',0,.4),cell('prune',2,.5)]);
  assert.equal(pairs.length,4);
  assert.equal(groups.find(g=>g.arm==='fixed_rule').kl.sd,null);
  approx(groups[0].kl.mean,.2);
  approx(groups[0].kl.sd,.1);
  approx(groups.find(g=>g.arm==='fixed_rule').seedMeanDelta,-.2);
  const paired=pairs.find(p=>p.arm==='prune');
  assert.equal(paired.seed,2);
  assert.equal(paired.referenceSeed,2);
  approx(paired.kl[0].delta,-.2);approx(paired.kl[0].high,-.2);
  approx(paired.logPpl[1].delta,-.2);
  assert.equal(paired.inMargin,true);
});
test('reject duplicates, wrong seed, invalid targets and independent comparisons across budgets',()=>{
  assert.throws(()=>run([cell('prune',0),cell('prune',0)]));
  assert.throws(()=>run([cell('uniform_prune',1)]));
  assert.throws(()=>run([cell('hybrid',0,.3,.4)]));
  assert.equal(run([cell('hybrid',0),cell('prune',0,.3,.1)]).pairs.length,0);
});
test('missing, reordered or inconsistent windows cannot receive an interval',()=>{
  for(const mutate of [
    t=>t.window_tokens[5]--,t=>t.window_nll.pop(),t=>t.window_dense_nll[28]++,
    t=>t.window_kl[13]=null,t=>t.window_kl[12]++,t=>t.context_len=512
  ]){
    const reference=cell('svd',0);
    mutate(reference.test);
    const pair=run([cell('hybrid',0),reference]).pairs[0];
    assert.ok(pair.reason);assert.equal(pair.kl,undefined);
  }
});
test('report failed rows and distinguish the anchor margin from mere band feasibility',()=>{
  const ref=cell('prune',0);
  ref.whole_model_cost-=247000;
  ref.whole_model_realized=1-ref.whole_model_cost/493961216;
  const result=run([cell('hybrid',0),ref,{arm:'svd',seed:1,target:.2,status:'failed'}]);
  assert.equal(result.excluded.length,1);
  assert.equal(result.pairs[0].inMargin,false);
  assert.equal(result.groups[1].seedMeanDelta,undefined);
});
