"use strict";
let catalog=[], section='matrix', report=null, chart=null, plotSpec=null, statsWorker=null;
const matrix=[
  ['Hybrid search','Select OBS or SVD per block',['hybrid']],
  ['Pruning only','Search OBS levels',['prune']],
  ['SVD only','Search whitened SVD ranks',['svd']],
  ['Fixed rule','SVD on attention, OBS on MLP',['fixed_rule']],
  ['Uniform allocation','Shared levels with budget repair',['uniform_prune','uniform_svd']],
  ['Random search','Random feasible allocations',['random']]
];
const staticArm=arm=>['fixed_rule','uniform_prune','uniform_svd'].includes(arm);
const gridCount=p=>p.targets.length*p.arms.reduce((n,a)=>n+(staticArm(a)?1:3),0);
const fullPlan=()=>({batch:4,every:10,arms:matrix.flatMap(m=>m[2]),targets:[10,20,30]});
let plan=fullPlan();
const probeName=k=>catalog.find(p=>p.key===k)?.title||k;
const labelOf=a=>Object.hasOwn(arms,a)?arms[a]:'Unknown';
const fmt=x=>Number.isFinite(x)?String(Number(x.toPrecision(6))):'—';
const percent=x=>Number.isFinite(x)?fmt(x*100)+'%':'—';

function experimentsPage(){
  return `<div class="heading"><div><h1>Experiments</h1><p>Qwen2.5-0.5B · 48 blocks · EvoHybrid</p></div>
    <div class="segments exp-tabs">${[['matrix','Thesis matrix'],['probes','Decision probes']].map(([id,text])=>
    `<button data-do="section" data-section="${id}" aria-pressed="${id===section}">${text}</button>`).join('')}</div></div>
    ${section==='matrix'?matrixPage():probePage()}`;
}
function matrixPage(){
  const n=gridCount(plan);
  return `<div class="layout"><section class="panel paper">
    <div class="line"><h2>${icon('list')}Methods and seeds</h2><button class="text" data-do="all">Select full matrix</button></div>
    <p class="hint">Choose a subset or run all six modes at the selected budgets.</p>
    <div class="methodRow head"><span>Mode</span><span>Seeds</span><span>Runs</span></div>
    ${matrix.map(([name,description,keys],i)=>{
      const selected=keys.filter(k=>plan.arms.includes(k)), series=!staticArm(keys[0]);
      return `<div class="methodRow">
        <div><label><input type="checkbox" data-method="${i}" ${selected.length===keys.length?'checked':''}><strong>${name}</strong></label>
          <small>${description}</small>${keys.length===2?`<div class="variants">${keys.map((k,j)=>
            `<label><input type="checkbox" data-variant="${k}" ${selected.includes(k)?'checked':''}>${j?'All SVD':'All OBS'}</label>`).join('')}</div>`:''}</div>
        <span class="seeds">${series?[0,1,2].map(s=>`<b>${s}</b>`).join(''):'<span title="Seed 0 is the file identifier">Static · 0</span>'}</span>
        <strong>${gridCount({arms:selected,targets:plan.targets})}</strong></div>`;
    }).join('')}
    <p class="hint">Each static allocation runs once per budget. Uniform has two variants. Seed 0 identifies each static file.</p>
  </section>
  <aside class="panel paper plan">
    <div class="line"><h2>${icon('slider')}Run plan</h2>${pill(state?.checks.membership?'Connected':'Check cluster',state?.checks.membership?'good':'')}</div>
    <h3>Whole-model MAC reduction</h3>
    <div class="budgets">${[10,20,30].map(t=>`<label><input type="checkbox" data-budget="${t}" ${plan.targets.includes(t)?'checked':''}>${t}%</label>`).join('')}</div>
    <div class="count"><strong>${n}</strong> of 45 runs<small>${plan.arms.length} configurations · ${plan.targets.length} budgets</small>
      <progress value="${n}" max="45"></progress></div>
    <dl>${[['Search seeds','0, 1, 2'],['Generation limit','200'],['Test windows','146 × 2,048'],['Output','Test KL and PPL']].map(([k,v])=>`<div><dt>${k}</dt><dd>${v}</dd></div>`).join('')}</dl>
    ${checkpointFields(plan,'plan')}
    <div class="tip">${icon('info')}<span>The grid uses 8,192-token chunks. Check RAM and align ML versions across machines first.</span></div>
    ${n?'':'<p class="hint">Choose at least one method and one budget.</p>'}
    <button class="primary launch" data-do="review-plan" ${n?'':'disabled'}>${icon('play')}Review ${n} ${n===1?'run':'runs'}</button>
    <button class="bare preview" data-do="view-plan" ${n?'':'disabled'}>${icon('terminal')}View command</button>
  </aside></div>`;
}
function probePage(){
  return `<section class="panel paper"><div class="line"><h2>${icon('activity')}Decision probes</h2>
      <a class="text" target="_blank" rel="noopener" href="/probe-map">Evidence map ${icon('right')}</a></div>
    <p class="hint">Run individual diagnostics locally in Ubuntu. Archive opens the original evidence without running code.</p>
    ${catalog.map(p=>`<div class="probeRow"><div><strong>${esc(p.title)}</strong><small>${esc(p.purpose)}</small>
      <code>${esc(p.script.split('/').pop())}</code></div>
      <div>${p.archive?`<button class="text" data-do="archive" data-key="${p.key}">Archive ${icon('activity')}</button>`:''}
      ${p.resource==='Archive'?'<span class="muted">Read only</span>':`<button class="secondary" data-do="probe" data-key="${p.key}">${icon('play')}Run · ${p.resource}</button>`}</div></div>`).join('')}
    </section>`;
}
async function reviewProbe(key){
  const p=catalog.find(v=>v.key===key);
  const {command}=await api('probe',{key,preview:true});
  pending={op:'probe',key,confirm:hosts[1].ip};
  openDialog(p.title,`<p>${esc(p.purpose)}</p><p>Laptop · ${p.resource} · ${esc(hosts[1].ip)}</p>
    <div class="tip">${icon('info')}<span>${p.db?'Uses the configured database and records its build. Historical measurements can differ. ':''}
    ${p.resource==='GPU'?'Finish GPU work and stop the laptop worker first to avoid competing for memory. ':''}
    Saves logs and output in a separate directory in WSL.</span></div>
    ${commandBlock(command)}
    <div class="actions"><button class="secondary" data-do="close">Cancel</button>
    <button class="primary" data-do="confirm">Start probe</button></div>`);
}
function progressView(job,cells){
  const n=gridCount(job.options);
  return `<div class="completion"><b>${cells.length} of ${n} test results saved</b><progress max="${n}" value="${cells.length}"></progress></div>`;
}
function download(name,content,mime='application/json'){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([content],{type:mime}));
  a.download='evohybrid-'+name;a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),5000);
}
function table(head,rows){
  return `<div class="report data" tabindex="0"><table><thead><tr>${head.map(v=>`<th>${esc(v)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function openAnalysis(data,source,cells=[],archived=false){
  const kind=Array.isArray(data?.rows)?'grid':data?.key&&data?.data?'probe':
    Array.isArray(data?.candidates)?'check':Array.isArray(data?.history)?'trial':null;
  if(!kind)throw Error('Choose a grid summary, trial, compatibility check or dashboard probe JSON.');
  statsWorker?.terminate();
  report={data,kind,source,cells:kind==='grid'?data.rows.filter(r=>Array.isArray(r?.history)):cells,
    archived:archived||Boolean(data.archive),metric:0,target:null};
  if(kind==='grid'){
    statsWorker=new Worker('/statistics.js');
    statsWorker.onmessage=({data})=>{
      report.stats=data.result;report.error=data.error;
      statsWorker.terminate();
      if(view==='analysis')render();
    };
    statsWorker.onerror=()=>{report.error='Could not start the statistics worker.';if(view==='analysis')render();};
    statsWorker.postMessage(data);
  }
  modal.close();notice();
  if(view==='analysis')render();else location.hash='analysis';
  window.scrollTo(0,0);
}
function analysisPage(){
  const header=`<div class="heading"><div><h1>Analysis</h1><p>Explore recorded measurements and export the data behind each figure.</p></div>
    <button class="secondary" data-do="import">${icon('file')}Open JSON</button><input hidden type="file" accept=".json" id="jsonFile"></div>`;
  const sources=`<div class="line sources"><a href="#runs" class="text">${icon('history')}Run history</a>
    <label>Archived evidence <select id="archivePicker"><option value="">Choose a probe…</option>${catalog.filter(p=>p.archive).map(p=>
      `<option ${report?.archived&&report.data.key===p.key?'selected':''} value="${p.key}">${esc(p.title)}</option>`).join('')}</select></label></div>`;
  if(!report)return header+sources+`<div class="panel empty"><span class="modelMark">${icon('activity')}</span>
     <h2>Choose a result to inspect</h2><p>Open a completed job from Run history or a saved summary.json. You can also explore the recorded screening probe.</p>
     <button class="primary" data-do="archive" data-key="15_fitness_reliability">Plot screening reliability ${icon('arrow')}</button></div>`;
  const {data,kind,archived,source,error:problem}=report;
  const title=kind==='probe'?probeName(data.key):modes[kind];
  const hash=data.build_hash||data.data?.build_hash;
  return header+sources+`<section class="panel paper analysis">
    <div class="line"><h2>${esc(title)}</h2><button class="text" data-do="source">${icon('download')}Source JSON</button></div>
    <p class="hint origin">${archived?'Archived diagnostic · ':''}${esc(source)} ${hash?' · Build '+esc(String(hash).slice(0,12)):''}</p>
    ${archived?'<p class="tip">Historical protocol and build. Keep these diagnostics separate from thesis grid comparisons.</p>':''}
    ${kind==='grid'&&data.partial?'<p class="tip">Partial snapshot. Only completed cells are shown. Reopen the run to update this analysis.</p>':''}
    ${kind==='probe'?`<p class="hint">${esc(catalog.find(p=>p.key===data.key)?.purpose)}</p>`:''}
    ${problem?`<p class="error">${esc(problem)}</p>`:kind==='grid'&&!report.stats?'<p role="status">Calculating seed summaries and paired intervals…</p>':
     '<div id="visual"></div><div id="inference"></div>'}
  </section>`;
}

function figure(title,x,y,labels,series,type='bar'){
  const sets=Object.entries(series).map(([label,values])=>({label,values:values.map(v=>Number.isFinite(v)?v:null)}));
  return {title,x,y,labels,sets,type};
}
function probeFigures(key,d){
  const items=Object.entries;
  const keys=Object.keys;
  const transposed=(values,x,y,title)=>{
    const labels=keys(Object.values(values)[0]);
    return figure(title,x,y,labels,Object.fromEntries(items(values).map(([s,v])=>[s,labels.map(k=>v[k])])));
  };
  const metric=(obj,name,x,y,title)=>figure(title,x,y,keys(obj),{[title]:Object.values(obj).map(r=>r[name])},'line');
  if(key.startsWith('slope_')){
    const rows=Object.values(d.cell_means).sort((a,b)=>a.reduction_pp-b.reduction_pp);
    return [figure('Local MAC sensitivity','Realized reduction (%)','Mean fitness KL (nats/token)',rows.map(r=>r.reduction_pp),{'Cell mean':rows.map(r=>r.kl_mean)},'scatter')];
  }
  switch(key.split('_')[0]){
    case '29':{
      const labels=d.profiles.map(p=>p.name);
      const values=k=>d.profiles.map(p=>p[k]);
      return [
        figure('Median replay time','Profile','Seconds',labels,{'Full workload':values('median_s')}),
        figure('Peak GPU memory','Profile','GB (decimal)',labels,{
          'Allocated':values('peak_allocated_gb'),'Reserved':values('peak_reserved_gb')}),
        figure('Time by stage','Profile','Median seconds',labels,Object.fromEntries(
          ['Screen','Mid','Finalist'].map((name,k)=>[name,d.profiles.map(p=>p.stage_median_s?.[k])]))),
        figure('Speedup over Current','Profile','Relative speed',labels,{'Speedup':values('speedup')}),
        figure('Numerical agreement','Profile','Maximum absolute KL difference (nats/token)',labels,
          {'Difference from Current':values('max_abs_kl_delta')})
      ];
    }
    case '15':return [
      figure('Ranking reliability','Fitness tokens (doubling)','Correlation or agreement',keys(d.budgets),
        Object.fromEntries([['Spearman','spearman_mean'],['Kendall','kendall_mean'],['Top-1 agreement','top1_agreement']].map(
          ([name,k])=>[name,Object.values(d.budgets).map(r=>r[k])])),'line'),
      metric(d.budgets,'se_of_candidate_mean','Fitness tokens (doubling)','SE (nats/token)','Candidate uncertainty')];
    case '17':return [
      metric(d.measurements,'eval_seconds','Tokens (doubling)','Seconds','Full evaluation time'),
      metric(d.measurements,'peak_vram_gb','Tokens (doubling)','Peak VRAM (GB as recorded)','GPU memory')];
    case '18':return [
      metric(d.budgets,'se_of_paired_delta','Fitness tokens (doubling)','SE (nats/token)','Paired uncertainty'),
      metric(d.budgets,'sign_accuracy','Fitness tokens (doubling)','Fraction correct','Sign accuracy')];
    case '19':{
      const modules=Object.values(d.per_module);
      const steps=keys(modules[0].doubling);
      return [['frobenius_pct','Covariance drift','Frobenius change (%)'],['svd_residual_pct_of_new','SVD residual drift','Relative change (%)']].map(
        ([k,title,y])=>figure(title,'Layer and input space',y,keys(d.per_module),
          Object.fromEntries(steps.map(s=>[s,modules.map(r=>r.doubling[s]?.[k])]))));
    }
    case '20':return [figure('Historical split change','Cross-type probability','Attention share (%)',
      Object.values(d.runs).map(r=>r.p_cross_type),Object.fromEntries(['init','final'].map(
        k=>[k,Object.values(d.runs).map(r=>r[k+'_per_type'].attention.share*100)])))];
    case '22':return [figure('In-sample reconstruction error','Rung','Geometric mean of OBS / SVD error',
      keys(d.aggregates_by_rung),Object.fromEntries(['attention','mlp'].map(k=>[k,Object.values(d.aggregates_by_rung).map(r=>
        (r[k].executed||r[k]).geom_mean_prune_over_svd)])))];
    case '23':return items(d.blocks).map(([name,b])=>figure(name+' ladder','Rung','Projection MACs / token',
      b.prune.macs.map((_,i)=>i+1),{OBS:b.prune.macs,SVD:b.svd.macs}));
    case '24':return [transposed(d.executed_ratio_r4_over_r2,'Layer','Error ratio','In-sample error at rung 4 / rung 2')];
    case '25':return [['kl','Test KL (nats/token)'],['ppl','Test perplexity']].map(([k,title])=>
      figure(title,'Archived configuration',title,keys(d.results),Object.fromEntries(keys(d.protocols).map(
        s=>[s,Object.values(d.results).map(r=>r[s]?.[k])]))));
    case '26':return [transposed(d.within_config_drift_pct,'Layer and input space','Drift (%)','Calibration length sensitivity')];
    case '27':return [['kl','Test KL (nats/token)'],['ppl','Test perplexity']].map(([k,title])=>
      figure(title,'Archived configuration',title,keys(d.results),{[title]:Object.values(d.results).map(r=>r[k])}));
    case '28':return d.removed.map(n=>figure(n+' channels removed','Group size','In-sample relative error',d.groups,
      Object.fromEntries([...new Set(d.rows.map(r=>r.layer))].map(l=>['Layer '+l,d.groups.map(g=>
        d.rows.find(r=>r.layer===l&&r.group===g&&r.removed===n)?.err_vs_model_dense)]))));
    default:return [];
  }
}

function figures(){
  const {kind,data,stats,cells,target}=report;
  if(kind==='probe')return probeFigures(data.key,data.data);
  if(kind==='check')return [figure('Cross-GPU fitness spread','Candidate and stage','Max − min KL (nats/token)',
    data.candidates.map(c=>c.candidate+' · '+c.stage),{Spread:data.candidates.map(c=>c.spread)})];
  if(kind==='trial')return [figure('Hybrid search history','Generation','Search fitness KL (nats/token)',
    data.history.map((_,i)=>i),{'Parent fitness':data.history},'line')];
  const groups=stats.groups.filter(g=>g.target===target);
  const rows=data.rows.filter(r=>r.target===target&&(!r.status||r.status==='done')&&Number.isFinite(r.test?.kl)&&Number.isFinite(r.test?.ppl)&&r.test.ppl>0);
  const options=[
    ['Test KL','KL (nats/token)',r=>r.test.kl],
    ['Test perplexity','Perplexity',r=>r.test.ppl],
    ['Realized whole-model MAC reduction','Reduction (%)',r=>Number.isFinite(r.whole_model_realized)?r.whole_model_realized*100:null],
    ['Realized block MAC reduction','Reduction (%)',r=>Number.isFinite(r.target_block_realized)?r.target_block_realized*100:null],
    ['Attention share shift','Shift (percentage points)',r=>r.attention_share_shift==null?null:100*r.attention_share_shift]
  ].map(([title,y,read])=>{
    const series={};
    for(const seed of [0,1,2,'Static']){
      const values=groups.map(g=>{
        const row=rows.find(r=>r.arm===g.arm&&(staticArm(g.arm)?seed==='Static':r.seed===seed));
        return row?read(row):null;
      });
      if(values.some(Number.isFinite))series[seed==='Static'?seed:'Seed '+seed]=values;
    }
    return figure(title+' · '+percent(target),'Method',y,groups.map(g=>labelOf(g.arm)),series);
  });
  const pairs=stats.pairs.filter(p=>p.target===target&&p.kl);
  if(pairs.length){
    options.splice(2,0,figure('Paired test KL · '+percent(target),
      'Reference and hybrid seed (* outside or unknown MAC margin)','Hybrid − reference (nats/token)',
      pairs.map(p=>labelOf(p.arm)+' · '+p.seed+(p.inMargin?'':' *')),
      {'Δ KL':pairs.map(p=>p.kl[0].delta),'95% lower':pairs.map(p=>p.kl[0].low),
        '95% upper':pairs.map(p=>p.kl[0].high)},'interval'));
  }
  for(const a of ['hybrid','svd','prune','random']){
    const selected=cells.filter(c=>c.target===target && c.arm===a && c.history.length);
    if(!selected.length)continue;
    const length=Math.max(...selected.map(c=>c.history.length));
    options.push(figure(labelOf(a)+' search · '+percent(target),'Generation',
      a==='random'?'Screening fitness KL (nats/token)':'Parent fitness KL (nats/token)',
      Array.from({length},(_,i)=>i),Object.fromEntries(selected.map(c=>['Seed '+c.seed,c.history])),'line'));
  }
  return options.filter(o=>o.sets.length);
}

function clearPlot(){chart?.destroy();chart=null;plotSpec=null;}
function drawAnalysis(){
  if(!$('#visual'))return;
  try {
    const {stats,kind,data}=report;
    const targets=stats?[...new Set(stats.groups.map(g=>g.target))]:[];
    if(stats&&!targets.includes(report.target))report.target=targets[0];
    const options=figures();
    if(!options.length){
      $('#visual').innerHTML=`<pre class="auditText">${esc(data.data?.output||'No numeric series in this report. Download the source to inspect it.')}</pre>`;
      return;
    }
    const spec=options[report.metric]||options[0];
    plotSpec=spec;
    const rows=spec.labels.map((l,i)=>[l,...spec.sets.map(s=>s.values[i]??'—')]);
    const headings=[spec.x,...spec.sets.map(s=>s.label)];
    $('#visual').innerHTML=`<div class="plotTools">
       ${stats?`<label>Budget<select id="target">${targets.map(t=>`<option value="${t}" ${t===report.target?'selected':''}>${percent(t)}</option>`).join('')}</select></label>`:''}
       <label>Figure<select id="metric">${options.map((o,i)=>`<option value="${i}" ${spec===o?'selected':''}>${esc(o.title)}</option>`).join('')}</select></label>
       <div><button class="secondary" data-do="png">${icon('download')}PNG</button><button class="secondary" data-do="csv">CSV</button></div></div>
       <div class="canvas"><canvas role="img" aria-label="${esc(spec.title)}"></canvas></div>
       <details class="raw"><summary>Figure data · ${esc(spec.y)}</summary>${table(headings,rows)}</details>`;
    if(kind==='grid')$('#inference').innerHTML=statsView(stats,report.target)+allocationMap(report.cells,report.target)+`<details class="raw"><summary>Run-level metrics and MAC reductions</summary>
      ${resultTable('grid',{rows:data.rows.filter(r=>r.target===report.target&&(!r.status||r.status==='done')&&r.test)})}</details>`;
    if(kind==='trial')$('#inference').innerHTML='<p class="hint">Search fitness is measured on the optimized split. This diagnostic skips test evaluation.</p>'+resultTable(kind,data);
    if(kind==='probe'&&data.key==='29_gpu_batches'){
      const d=data.data;
      $('#inference').innerHTML=`<h3>${esc(d.gpu)}</h3>
        <p class="hint">Single-GPU fitness replay without Ray. Each profile changes both batch size and streamed chunk size. Memory peaks include setup and warm-up.</p>
        ${table(['Profile','Windows','Chunk tokens','Status','Median s','Speedup','Allocated GB','Reserved GB','Max |KL difference|'],
          d.profiles.map(p=>[p.name,p.windows.join('/'),p.chunk_tokens,p.status,fmt(p.median_s),fmt(p.speedup),
            fmt(p.peak_allocated_gb),fmt(p.peak_reserved_gb),fmt(p.max_abs_kl_delta)]))}`;
    }
    const colors=['#6646dc','#13877d','#d77920','#556080','#ae4070','#328bc6'];
    const subtitle=kind==='probe'?(report.archived?'Archived diagnostic · ':'Diagnostic · ')+probeName(data.key):
      kind==='trial'?'Fitness split only · '+report.source:report.source;
    const intervals=spec.type==='interval';
    const whiskers={id:'whiskers',beforeDatasetsDraw(c){
      if(!intervals)return;
      const {ctx,scales:{x,y}}=c;
      ctx.save();ctx.strokeStyle='#58607e';ctx.lineWidth=1.4;
      spec.labels.forEach((_,i)=>{
        const px=x.getPixelForValue(i),low=y.getPixelForValue(spec.sets[1].values[i]),
          high=y.getPixelForValue(spec.sets[2].values[i]);
        ctx.beginPath();ctx.moveTo(px,low);ctx.lineTo(px,high);
        for(const py of [low,high]){ctx.moveTo(px-5,py);ctx.lineTo(px+5,py);}
        ctx.stroke();
      });
      ctx.restore();
    }};
    chart=new Chart($('#visual canvas'),{
      type:intervals?'line':spec.type,
      data:{labels:spec.labels,datasets:spec.sets.map((s,i)=>({
        label:s.label,data:spec.type==='scatter'?s.values.map((v,j)=>({x:spec.labels[j],y:v})):s.values,
        backgroundColor:colors[i%colors.length],borderColor:colors[i%colors.length],borderWidth:2,
        showLine:spec.type==='line',pointStyle:['circle','rect','triangle','rectRot'][i%4],
        pointRadius:intervals?(i?0:4):spec.labels.length>50?1:3,
        maxBarThickness:46,borderRadius:2,skipNull:true,tension:0,spanGaps:false
      }))},
      plugins:[whiskers,{id:'whitePaper',beforeDraw({ctx,width,height}){ctx.save();ctx.fillStyle='white';ctx.fillRect(0,0,width,height);ctx.restore();}}],
      options:{animation:false,responsive:true,maintainAspectRatio:false,devicePixelRatio:2,layout:{padding:8},
        scales:{x:{offset:intervals||spec.type==='bar',title:{display:true,text:spec.x},grid:{display:false}},
          y:{beginAtZero:intervals||spec.type==='bar',grid:{color:context=>context.tick?.value===0?'#8990a5':'#e9eaf2'},title:{display:true,text:spec.y}}},
        interaction:{mode:intervals?'index':'nearest',intersect:!intervals},
        plugins:{title:{display:true,text:spec.title,color:'#212338',font:{size:15}},subtitle:{display:true,text:intervals?'95% paired intervals · 10-window circular blocks · 10,000 draws':subtitle},
          legend:{display:!intervals&&spec.sets.length>1,position:'bottom',labels:{usePointStyle:true,boxHeight:8}},
          tooltip:{callbacks:{label:item=>item.dataset.label+' · '+item.parsed.y}}}}
    });
  }catch(e){$('#visual').textContent='Unable to plot this report. '+e.message;}
}

function allocationMap(cells,t){
  const records=cells.filter(c=>c.target===t&&Array.isArray(c.allocation)&&c.allocation.length===48);
  if(!records.length)return '';
  const mapped=records.map(c=>new Map(c.allocation.map(b=>[b.block,b])));
  const operator={prune:'OBS',svd:'SVD',dense:'Dense'};
  return `<details class="raw"><summary>Per-block allocation map · 48 blocks</summary>
    <small>Each cell shows the operator and rung. Column numbers identify seeds. Hover for counted MACs.</small>
    <div class="report allocation" tabindex="0"><table><thead><tr><th>Block</th>${records.map(c=>`<th>${esc(labelOf(c.arm))} · ${esc(c.seed)}</th>`).join('')}</tr></thead>
    <tbody>${[...mapped[0].keys()].map(name=>`<tr><td>${esc(name)}</td>${mapped.map(m=>{
      const b=m.get(name);
      if(!b||!Object.hasOwn(operator,b.operator))return '<td>—</td>';
      return `<td class="${b.operator}" title="${esc(b.actual_macs)} MACs">${operator[b.operator]} ${esc(b.rung)}</td>`;
    }).join('')}</tr>`).join('')}</tbody></table></div></details>`;
}

function statsView(stats,t){
  const groups=stats.groups.filter(g=>g.target===t);
  const pairs=stats.pairs.filter(p=>p.target===t);
  const summary=d=>fmt(d.mean)+(d.n>1?' ['+fmt(d.min)+', '+fmt(d.max)+']':'');
  function interval(d){return '['+fmt(d.low)+', '+fmt(d.high)+']';}
  function pairTable(metric){
    return table(['Reference','Seeds H / ref','MAC margin','Δ','95% CI · b=10','Bootstrap SE','95% CI · b=5'],
      pairs.map(p=>[labelOf(p.arm),p.seed+' / '+p.referenceSeed,p.inMargin?'Both inside':p.residualMacs.includes(null)?'Unknown':'Unmatched',
      ...(p[metric]?[fmt(p[metric][0].delta),interval(p[metric][0]),fmt(p[metric][0].se),interval(p[metric][1])]:['—',p.reason,'—','—'])]));
  }
  return `<div class="line"><h2>Seed summary · ${percent(t)}</h2>
    <button class="text" data-do="stats">${icon('download')}Statistics JSON</button></div>
    <p class="hint">Mean [minimum, maximum] and sample SD across available seeds. Static methods have one observation. No pooling across budgets.</p>
    ${stats.excluded.length?`<p class="error">${stats.excluded.length} failed or incomplete rows excluded from this report.</p>`:''}
    ${table(['Method','Seeds','Test KL','SD','Test PPL','SD','Mean Δ KL vs ref¹'],groups.map(g=>[labelOf(g.arm),
       staticArm(g.arm)?'Static':g.seeds.join(', ')+(g.seeds.length!==g.expected?' (partial)':''),
       summary(g.kl),fmt(g.kl.sd),summary(g.ppl),fmt(g.ppl.sd),fmt(g.seedMeanDelta)]))}
    <p class="hint">¹ Hybrid minus the named reference in nats/token, shown only for three paired seeds. Negative differences favor hybrid.</p>
    <h2>Paired differences</h2>
    ${pairs.length?`<p class="hint">Each hybrid seed uses the same reference seed or the single static allocation. The primary contrast is test KL. The secondary contrast is log perplexity.</p>
    ${pairTable('kl')}
    <details class="raw"><summary>Secondary analysis · Δ log perplexity</summary>${pairTable('logPpl')}</details>
    <div class="tip">${icon('info')}<span>Raw runs only. Both costs must be within 0.05 percentage points of the target anchor. Unmatched intervals are descriptive. No adjustment, materiality decision or cross-budget claim is made.</span></div>
    <p class="hint">Paired circular moving-block bootstrap over 146 ordered windows of 2,048 tokens. 10,000 draws, seed 365, percentile 95% intervals, block length 10 and sensitivity at 5. Pairing checks window counts, scored tokens, aggregate metrics and dense reference values within one build. Intervals condition on these allocations and this test stream.</p>`:
    '<p class="hint">Include hybrid and a comparator at the same budget and seed in one grid to calculate paired intervals.</p>'}`;
}

function csvField(value){
  let s=String(value??'');
  if(typeof value==='string'&&/^[\s]*[=+@-]/.test(s))s="'"+s;
  return '"'+s.replaceAll('"','""')+'"';
}
async function loadArchive(key){
  const data=await api('archive',{key});
  openAnalysis(data,data.source,[],true);
}
async function labAction(action,el){
  switch(action){
    case 'section':section=el.dataset.section;render();return;
    case 'all':plan=fullPlan();render();return;
    case 'review-plan':case 'view-plan':return review('grid',0,action==='view-plan',plan);
    case 'archive':return loadArchive(el.dataset.key);
    case 'probe':return reviewProbe(el.dataset.key);
    case 'snapshot':{
      const saved=await api('snapshot',{id:el.dataset.id});
      if(modal.open&&watching===el.dataset.id)openAnalysis(saved,el.dataset.id);
      return;
    }
    case 'save-log':download(watching+'.log',$('#log').textContent,'text/plain');return;
    case 'import':$('#jsonFile').click();return;
    case 'source':download('source.json',JSON.stringify(report.data,null,2));return;
    case 'stats':download('statistics.json',JSON.stringify(report.stats,null,2));return;
    case 'png':{
      const a=document.createElement('a');a.download='evohybrid-'+plotSpec.title.replace(/[^a-z0-9]+/gi,'-')+'.png';
      a.href=chart.toBase64Image();a.click();return;
    }
    case 'csv':{
      const {x,y,labels,sets}=plotSpec;
      const rows=[[x,...sets.map(s=>s.label+' · '+y)],...labels.map((l,i)=>[l,...sets.map(s=>s.values[i])])];
      download('figure.csv',rows.map(r=>r.map(csvField).join(',')).join('\r\n'),'text/csv;charset=utf-8');return;
    }
  }
}

document.addEventListener('change',async e=>{
  const el=e.target;
  try{
    if(['planbatch','planevery'].includes(el.id))plan[el.id.slice(4)]=Number(el.value);
    if(el.matches('[data-method],[data-budget],[data-variant]')){
      const key=el.hasAttribute('data-budget')?'targets':'arms';
      const values=key==='targets'?[Number(el.dataset.budget)]:el.dataset.variant?[el.dataset.variant]:matrix[Number(el.dataset.method)][2];
      plan[key]=fullPlan()[key].filter(v=>values.includes(v)?el.checked:plan[key].includes(v));
      const focus=Array.from(document.querySelectorAll('.paper input')).indexOf(el);
      render();
      document.querySelectorAll('.paper input')[focus]?.focus({preventScroll:true});
    }
    if(el.id==='archivePicker'&&el.value)await loadArchive(el.value);
    if(el.id==='metric'){report.metric=Number(el.value);render();$('#metric')?.focus({preventScroll:true});}
    if(el.id==='target'){report.target=Number(el.value);report.metric=0;render();$('#target').focus({preventScroll:true});}
    if(el.id==='jsonFile'&&el.files.length){
      const f=el.files[0];
      el.value='';
      if(f.size>32*1024*1024)throw Error('Choose a JSON report smaller than 32 MiB.');
      openAnalysis(JSON.parse(await f.text()),f.name);
    }
  }catch(e){error(e);}
});
