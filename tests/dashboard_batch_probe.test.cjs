const test = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

test('GPU diagnostic plots retain failed profiles without imputing speed or zero time', () => {
  const ctx = vm.createContext({document:{addEventListener(){}}});
  vm.runInContext(fs.readFileSync(require.resolve('../dashboard/lab.js'),'utf8'),ctx);
  const plots=ctx.probeFigures('29_gpu_batches',{profiles:[
    {name:'Current',median_s:12,stage_median_s:[5,4,3],peak_allocated_gb:4,speedup:1,max_abs_kl_delta:0},
    {name:'Moderate',median_s:10,stage_median_s:[4,4,2],peak_allocated_gb:6,speedup:1.2,max_abs_kl_delta:1e-6},
    {name:'High',status:'out of memory',peak_allocated_gb:7}
  ]});
  assert.equal(plots.length,5);
  assert.deepEqual([...plots[0].sets[0].values],[12,10,null]);
  assert.deepEqual([...plots[1].sets[0].values],[4,6,7]);
  assert.deepEqual([...plots[2].sets[2].values],[3,2,null]);
  assert.deepEqual([...plots[3].sets[0].values],[1,1.2,null]);
  assert.deepEqual([...plots[4].sets[0].values],[0,1e-6,null]);
});
