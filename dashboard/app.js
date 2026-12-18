"use strict";
const $ = selector => document.querySelector(selector);
const esc = v => String(v ?? "").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const paths = {
  book:'M12 6Q8 3 2 5v14q6-2 10 1 4-3 10-1V5q-6-2-10 1v14',
  gear:'M9 5l.7-2h4.6l.7 2 2 1 2.4-.4 2.2 4-1.8 1.6v2l1.8 1.5-2.3 4-2.3-.5-2 1L14.3 22H9.7L9 19.3l-2-1-2.3.5-2.3-4 1.8-1.6v-2L2.4 9.6l2.2-4 2.5.4z M15.4 12a3.4 3.4 0 1 1-6.8 0 3.4 3.4 0 1 1 6.8 0',
  nodes:'M9 3h6v5H9zM2 16h7v5H2zM15 16h7v5h-7zM12 8v4M5.5 16v-4h13v4',
  refresh:'M21 10a9 9 0 0 0-15.4-4.3L3 9m0-6v6h6M3 14a9 9 0 0 0 15.4 4.3L21 15v6m0-6h-6',
  arrow:'M5 12h14m-6-6 6 6-6 6',right:'M9 6l6 6-6 6',down:'M6 9l6 6 6-6',
  close:'M6 6l12 12M18 6 6 18',check:'m5 12 4 4L19 6',
  tick:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M7.5 12l3 3 6-6',
  list:'m3 6 2 2 4-5M12 6h9M3 14l2 2 4-5m3 3h9m-9 6h9',
  terminal:'m4 6 6 6-6 6m9 0h7',plus:'M12 5v14M5 12h14',play:'M6 4l13 8-13 8z',
  slider:'M3 6h4m5 0h9M3 17h9m5 0h4M12 6a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0m5 11a2.5 2.5 0 1 1-5 0 2.5 2.5 0 1 1 5 0',
  cube:'M12 2 2 7v10l10 5 10-5V7zM2 7l10 5 10-5M12 12v10M7 4.5l10 5',
  info:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 11v5m0-9v.4',
  clock:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M12 6v6l4 2',
  download:'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5',copy:'M9 9h12v12H9zm6-4V3H3v12h2',
  server:'M3 3h18v7H3zM3 14h18v7H3zm4 3.5h1M7 6.5h1',
  laptop:'M4 17V5h16v12M2 17h20v2H2z',activity:'M2 12h5l3-8 4 16 3-8h5',
  history:'M3 12a9 9 0 1 0 2-6L3 9V3m0 6h6m3-2v5l4 2',
  stop:'M5 5h14v14H5z',file:'M6 3h8l5 5v13H6zM14 3v5h5M9 12h7m-7 4h6',
};
const icon = name => `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`;
document.querySelectorAll('[data-icon]').forEach(el=>el.outerHTML=icon(el.dataset.icon));
const page=$('#page'), modal=$('#modal'), dialog=$('#dialogBody');
let hosts=[], state=null, jobs=null, mode='check', view='workspace', busy=false, timer, watching, pending;
let opts={scheduler:"legacy",verify:false,every:10,batch:4,chunk:1024,target:20,generations:1,seed:0,arms:['hybrid'],targets:[20]};
const names=['PC 1','Laptop','PC 2'], role=['Head','Worker','Worker'];
const modes={check:'Compatibility check',trial:'Hybrid trial',grid:'Thesis grid',probe:'Decision probe'};
const arms={hybrid:'Hybrid',prune:'Prune only',svd:'SVD only',fixed_rule:'Fixed rule',uniform_prune:'Uniform pruning',uniform_svd:'Uniform SVD',random:'Random search'};
const checks={
 network:['LAN & SSH','Check LAN addresses in Ubuntu. Confirm that this laptop can log in to remote nodes with the dedicated SSH key.'],
 environment:['Python, Ray & GPUs','Use Python 3.11.9 and Ray 2.61.0. Each node needs a CUDA GPU with BF16 support.'],
 revision:['Code revision','Every node needs a clean copy of the same commit. Check the runtime paths under Settings.'],
 checkpointing:['Checkpoint support','Trial and Grid require src/evohybrid/checkpoints.py on every machine. Select the same updated runtime checkout in each machine’s Settings, then refresh.'],
 optimized:['Search options','Trial and Grid require a runtime with GPU scheduling and finalist verification. Check the runtime path in Machines → Settings on every node.'],
 database:['Database manifest','Compare the manifest, block files and build configuration. Use Verify files for a full comparison.'],
 token:['Ray authentication','Use the same dedicated token on every node at ~/.ray/evohybrid.token, readable only by its owner.'],
 packages:['ML package versions','Align PyTorch, CUDA, Transformers, datasets and NumPy before the grid. See the guide for an isolated environment.'],
 membership:['Cluster membership','Start the head, join each worker and refresh after 45 seconds. Verify inbound access on the trusted LAN.']
};
const session=$('meta[name=session]').content;
async function api(op, params={}) {
  const res=await fetch('/api',{method:'POST',headers:{'Content-Type':'application/json','X-Session':session},body:JSON.stringify({op,...params})});
  const data=await res.json();
  if(!res.ok) throw new Error(data.error||'Dashboard unavailable.');
  return data.result;
}
function notice(msg='',tone='') {
  const box=$('#notice');
  box.className=tone;
  box.innerHTML=msg?`${icon(tone==='good'?'tick':'info')}<span>${esc(msg)}</span><button class="bare" data-do="dismiss" aria-label="Dismiss">${icon('close')}</button>`:'';
}
function error(e){
  if(modal.open && $('#dialogError')) $('#dialogError').textContent=e.message;
  else notice(e.message,'bad');
}
function openDialog(title,body,wide=false) {
  clearTimeout(timer);
  modal.className=wide?'wide':'';
  dialog.innerHTML=`<div class="line"><h2 id="modalTitle">${esc(title)}</h2><button class="square" data-do="close" aria-label="Close">${icon('close')}</button></div><div id="dialogError" role="alert"></div>${body}`;
  if(!modal.open) modal.showModal();
  modal.scrollTop=0;
}
function loading(on,label='Working…'){
  busy=on;
  document.body.classList.toggle('busy',on);
  if(on) { notice(label,'loading'); $('#notice').scrollIntoView({block:'nearest'}); }
}
function pill(label,tone=''){return `<span class="pill ${tone}"><b></b>${esc(label)}</span>`}
function facts(i){return state?.facts[i]}
function assigned(i){return state?.facts[0]?.members?.some(m=>m.ip===hosts[i].ip && m.gpus===1)}
function nodeStatus(i){
  const f=facts(i);
  if(!f)return pill('Unchecked');
  if(!f.hostname)return pill('Unreachable','bad');
  if(assigned(i)&&f.raylet)return pill('Connected','good');
  return f.raylet?pill('Unconfirmed','warn'):pill('Ray stopped','warn');
}
function heading(title,desc,action='inspect'){
  return `<div class="heading"><div><h1>${title}</h1><p>${esc(desc)}</p></div>
    <button class="primary" data-do="${action}">${icon('refresh')}${action==='sync'?'Refresh history':state?'Refresh cluster':'Inspect cluster'}</button></div>`;
}
function topology(){
  const online=hosts.filter((h,i)=>assigned(i) && facts(i)?.raylet).length;
  return `<section class="panel topology"><div class="line"><h2>${icon('nodes')}Cluster topology</h2>
     <button class="text" data-do="machines">Manage ${icon('right')}</button></div>
    <div class="network"><img src="/machines.svg" alt="Head workstation connected to the laptop over a local network">
      <span class="linkStatus ${state?.checks.membership?'connected':''}">${state?online+' / '+hosts.length+' on Ray':'Local network'}</span>
      <div class="nodeLabels">${hosts.slice(0,2).map((h,i)=>`<button data-do="node" data-i="${i}" class="node"><strong>${names[i]} <span>${role[i]}</span></strong><span class="ip">${esc(h.ip)}</span></button>`).join('')}</div>
    </div>
    <div class="machineRow">${hosts.map((h,i)=>`<button data-do="node" data-i="${i}">${icon(i===1?'laptop':'server')}<span>${i===2?'PC 2 · ':''}${esc(facts(i)?.gpu?.replace('NVIDIA GeForce ','') || (i===0?'Head GPU':'Worker GPU'))}</span>${nodeStatus(i)}</button>`).join('')}</div>
  </section>`;
}
function readiness(full=false){
  const passed=state?Object.values(state.checks).filter(Boolean).length:0;
  const list=Object.entries(checks);
  return `<section class="panel preflight"><div class="line"><h2>${icon('list')}Preflight checks</h2>
    <span class="muted">${state?`${passed} of ${list.length} passed`:'Awaiting inspection'}</span></div>
    <div class="checks ${full?'full':''}">${list.map(([key,[label,help]])=>{
       const val=state?.checks[key];
       return `<details class="${val===true?'good':val===false?'warn':''}"><summary><span class="bullet">${val===true?icon('check'):val===false?'!':''}</span>${label}${icon('down')}</summary><p>${help}</p></details>`;
    }).join('')}</div>
    <div class="preFoot"><span>${icon('clock')} ${state?'Inspected '+new Date(state.time*1000).toLocaleTimeString():'No checks run this session'}</span>
    <button class="text" data-do="verify">Verify files</button></div></section>`;
}
function segments(key,values,selected,label) {
  return `<div class="segments" role="group" aria-label="${label}">${Object.entries(values).map(([k,v])=>`<button data-do="select" data-key="${key}" data-value="${k}" aria-pressed="${String(selected)===k}">${v}</button>`).join('')}</div>`;
}
function choices(key,options) {
  return `<div class="choices">${Object.entries(options).map(([k,v])=>`<label><input type="checkbox" data-option="${key}" value="${k}" ${opts[key].includes(key==='targets'?Number(k):k)?'checked':''}>${v}</label>`).join('')}</div>`;
}
function checkpointFields(options,prefix){
  return `<div class="two">
    <label class="field">GPU batch (screen / later)<select id="${prefix}batch">
      ${[1,2,4].map(n=>`<option value="${n}" ${options.batch===n?'selected':''}>${n} / ${Math.max(1,n/2)} windows</option>`).join('')}
    </select></label>
    <label class="field">Save every (generations)<input type="number" id="${prefix}every" min="1" max="200" value="${options.every}" required></label>
  </div><p class="hint">Batch size sets windows per GPU forward pass. Pausing and finishing also save a checkpoint.</p>`;
}
function configuration(){
  const targets={10:'10%',20:'20%',30:'30%'};
  const active=jobs?.find(j=>j.state==='running');
  return `<section class="panel config"><h2>${icon('slider')}Run configuration</h2>
    <div class="model"><span class="modelMark">${icon('cube')}</span><div><strong>Qwen2.5-0.5B</strong><small>48 blocks · BF16</small></div><span>Ray</span></div>
    <h3>Run type</h3>${segments('mode',{check:'Check',trial:'Trial',grid:'Grid'},mode,'Run type')}
    <p class="hint">${{check:'Compare two candidates across all three stages on every GPU.',trial:'Run a short hybrid search without held-out evaluation.',grid:'Evaluate the selected methods with held-out test KL and perplexity.'}[mode]}</p>
    ${mode!=='grid'?`<label class="field">Stream chunk size<select id="chunk">${[512,1024,2048,4096,8192].map(n=>`<option value="${n}" ${opts.chunk===n?'selected':''}>${n.toLocaleString('en-US')} tokens</option>`).join('')}</select></label>`:''}
    ${mode==='check'?`<div class="stageList"><h3>Fitness stages</h3>${['Screen','Mid','Finalist'].map((s,i)=>`<div><span>${s}</span><span class="track"><b></b></span><span>${['8,192','32,768','65,536'][i]}</span></div>`).join('')}</div>`:''}
    ${mode==='trial'?`<h3>Whole-model MAC reduction</h3>${segments('target',targets,opts.target,'MAC reduction')}
       <div class="two"><label class="field">Generations<input type="number" id="generations" min="1" max="200" value="${opts.generations}"></label><label class="field">Seed<select id="seed">${[0,1,2].map(n=>`<option ${opts.seed===n?'selected':''}>${n}</option>`).join('')}</select></label></div>`:''}
    ${mode==='grid'?`<h3>Whole-model MAC reduction</h3>${choices('targets',targets)}<h3>Methods</h3>${choices('arms',arms)}<p class="hint">Up to 200 generations · seeds 0, 1, 2. Static methods run once per budget.</p><a class="text planner" href="#experiments">Plan all six modes and seeds ${icon('arrow')}</a>`:''}
    ${mode==='trial'?`<label class="field">GPU scheduling<select id="scheduler">
      <option value="legacy">Legacy (longest idle)</option>
      <option value="adaptive" ${opts.scheduler==='adaptive'?'selected':''}>Adaptive (measured speed)</option>
    </select></label><label><input type="checkbox" id="verify" ${opts.verify?'checked':''}> Verify finalist on all stages</label>
    <p class="hint">GPU assignment can affect KL and selection. Verification records a second score without replacing the search score.</p>`:''}
    ${mode==='trial'||mode==='grid'?checkpointFields(opts,''):''}
    <div class="tip">${icon('info')}<span>${mode==='grid'?'Grid runs use 8,192-token chunks. The previous WSL run hit its RAM limit at this size.':opts.chunk===1024?'1,024 tokens lowers streamed memory use. Check WSL memory before a longer run.':'Smaller chunks reduce streamed memory use. Stage 1 still caches 8,192 tokens.'}</span></div>
    ${active?`<button class="primary launch" data-do="detail" data-id="${esc(active.id)}">${icon('activity')}View running job</button>`:`<button class="primary launch" data-do="review">${icon('play')}Review ${mode==='grid'?'grid':mode}</button>`}
    <button class="bare preview" data-do="command">${icon('terminal')}View command</button>
  </section>`;
}
function workspace(){
  return `${heading('Distributed search','Manage your Ray cluster and run compression experiments.')}
    <div class="layout"><div class="stack">${topology()}${readiness()}</div><div id="config">${configuration()}</div></div>`;
}
function nodeCard(h,i){
  const f=facts(i);
  const items=[['LAN address',h.ip],['GPU',f?.gpu],['Free / total RAM',f?.memory?`${f.available} / ${f.memory} GiB`:null],['Python / Ray',f?.python?`${f.python} / ${f.ray}`:null],['PyTorch',f?.torch],['CUDA',f?.cuda],['Revision',f?.commit?.slice(0,9)],['ML libraries',f?.transformers?'HF '+f.transformers+' · NumPy '+f.numpy+' · datasets '+f.datasets:null],['Database',f?.files?'48 blocks':null]];
  return `<section class="panel nodecard"><div class="line"><h2>${icon(i===1?'laptop':'server')}${names[i]}</h2>${nodeStatus(i)}</div>
    <p>${role[i]} · ${i===1?'Local WSL':esc(h.user)+' via SSH'}</p>
    <dl>${items.map(([k,v])=>`<div><dt>${k}</dt><dd>${esc(v||'—')}</dd></div>`).join('')}</dl>
    ${f?.checkpointing===false?`<p class="error">Checkpoint support missing from <code>${esc(h.run)}</code>. Update the runtime path in Settings.</p>`:''}
    ${f?.optimized===false?`<p class="error">Scheduling and verification options are unavailable in <code>${esc(h.run)}</code>. Select the optimized runtime in Settings.</p>`:''}
    ${(f?.errors||[]).map(msg=>`<p class="error">${esc(msg)}</p>`).join('')}
    <div class="actions"><button class="secondary" data-do="settings" data-i="${i}">Settings</button>
    <button class="${f?.raylet?'danger':'primary'}" data-do="${f?.raylet?'stop':'start'}" data-i="${i}">${f?.raylet?'Stop Ray':i===0?'Start head':'Join worker'}</button></div></section>`;
}
function machines(){
  return heading('Machines','Start PC 1 before joining the workers. Check membership again after 45 seconds.')+
    `<div class="cards">${hosts.map(nodeCard).join('')}</div><div class="lower">${readiness(true)}</div>`;
}
function runState(j){
  if(j.pausing)return pill('Pausing','warn');
  return pill(j.state[0].toUpperCase()+j.state.slice(1),({completed:'good',running:'live',cancelled:'',failed:'bad',interrupted:'warn',paused:'warn'})[j.state]);
}
function jobTitle(j){
  if(j.kind==='probe')return 'Laptop · '+probeName(j.options.key);
  if(j.kind==='check')return `${j.options.chunk.toLocaleString()} tokens per chunk`;
  if(j.kind==='trial')return `${j.options.target}% · ${j.options.generations} gen · seed ${j.options.seed}`;
  return `${j.options.arms.length} methods · ${j.options.targets.map(t=>t+'%').join(', ')}`;
}
function historyPage(){
  return heading('Run history','Refresh to load PC 1 over SSH and local laptop probes.','sync')+`<div class="line historyTools"><button class="text" data-do="local-history">${icon('laptop')}Load laptop probes only</button><a href="#analysis">Analyze a saved report ${icon('right')}</a></div><section class="panel history">${!jobs?.length?
    `<div class="empty">${icon('history')}<h2>${jobs?'No runs loaded':'Load logs and results'}</h2><p>Open a run to follow its log, view plots or export results.</p>
    <button class="secondary" data-do="sync">Load history</button></div>`:
    jobs.map(j=>`<button class="record" data-do="detail" data-id="${esc(j.id)}"><span class="modelMark">${icon(j.kind==='check'?'tick':'activity')}</span><span><strong>${esc(modes[j.kind])}</strong><small>${esc(jobTitle(j))}</small></span><span class="date">${esc(new Date(j.started*1000).toLocaleString())}</span>${runState(j)}${icon('right')}</button>`).join('')}</section>`;
}
function render(){
  clearPlot();
  view=['machines','runs','experiments','analysis'].includes(location.hash.slice(1))?location.hash.slice(1):'workspace';
  document.querySelectorAll('nav a').forEach(n=>n.dataset.nav===view?n.setAttribute('aria-current','page'):n.removeAttribute('aria-current'));
  page.innerHTML=view==='machines'?machines():view==='runs'?historyPage():view==='experiments'?experimentsPage():view==='analysis'?analysisPage():workspace();
  if(view==='analysis')drawAnalysis();
  const uniform=$('[data-method="4"]');
  if(uniform)uniform.indeterminate=plan.arms.includes('uniform_prune')!==plan.arms.includes('uniform_svd');
}
function settings(index=0,draft=hosts){
  const remote=draft.length===3;
  openDialog('Connection settings',`<p>Stored on your laptop. Use Linux paths and the same clean revision on all machines.</p>
  <form id="settingsForm">${draft.map((h,i)=>`<details class="settings" ${i===index?'open':''}><summary>${icon(i===1?'laptop':'server')}${names[i]} · ${role[i]}${icon('down')}</summary>
    <div class="fields">${[['ip','LAN IPv4 address'],['user','SSH username'],['venv','Virtual environment'],['run','Clean checkout'],['db','Database directory']].filter(([k])=>i!==1||k!=='user').map(([k,label])=>`<label class="field">${label}<input name="${i}-${k}" required autocomplete="off" value="${esc(h[k])}"></label>`).join('')}</div></details>`).join('')}
    <button class="text extra" type="button" data-do="${remote?'remove':'add'}">${icon(remote?'close':'plus')}${remote?'Remove PC 2 from profile':'Add a second remote worker'}</button>
    <p class="hint">Remote machines use ~/.ssh/evohybrid and verified SSH host keys. The dedicated token stays at ~/.ray/evohybrid.token. Saving settings does not restart Ray.</p>
    <div class="actions"><button type="button" class="secondary" data-do="close">Cancel</button><button class="primary">Save settings</button></div></form>`);
}
function readSettings(){
  const data=new FormData($('#settingsForm'));
  return Array.from(dialog.querySelectorAll('details.settings'),(_,i)=>Object.fromEntries(['ip','user','venv','run','db'].map(k=>[k,String(data.get(i+'-'+k)||'').trim()])));
}
function guide(){
  openDialog('Connect your cluster',`<ol class="guide">
    <li><b>Confirm both LAN addresses</b><p>Run <code>ip -br -4 addr</code> in Ubuntu. Use mirrored WSL networking and verify each SSH host key. Enter the paths under Settings.</p></li>
    <li><b>Inspect the machines</b><p>Compare the clean Git revisions, Python and Ray versions, model database and token. Verify files reads every database file on each machine.</p></li>
    <li><b>Allow trusted peers only</b><p>Keep Ray on a controlled LAN. Restrict TCP 6379 on the head and TCP 8076–8081 and 10002–10100 on each node. The dashboard never opens ports. Use the temporary PowerShell rule in the guide and remove it when finished.</p></li>
    <li><b>Join and check</b><p>Start the head and join the workers on Machines. Wait 45 seconds, refresh, then try a 1,024-token check. Confirm both GPUs finish all three stages before launching a trial. The full grid uses the larger default chunk.</p></li>
    <li><b>Finish safely</b><p>End active jobs first. Stop workers before the head and verify that temporary firewall access has been removed.</p></li></ol>
    <div class="actions"><a class="secondary" target="_blank" rel="noopener" href="/guide">Open LAN runbook</a><button class="primary" data-do="machines">View machines</button></div>`);
}
function commandBlock(cmd){
  return `<div class="command"><div class="line"><b>Command</b><button class="bare" data-do="copy" aria-label="Copy command">${icon('copy')}Copy</button></div><pre id="cmd">${esc(cmd)}</pre></div>`;
}
async function review(action,node,previewOnly=false,selection=opts){
  const run=!!modes[action];
  const {command}=await api(action,{node,options:selection,preview:true});
  const title=run?modes[action]:action==='stop'?'Stop Ray on '+names[node]:node?'Join '+names[node]:'Start PC 1';
  const blockers=run?Object.keys(checks).filter(k=>!state?.checks[k]&&(k!=='packages'||action==='grid')&&(action!=='check'||!['checkpointing','optimized'].includes(k))):[];
  const missing=state?.facts.flatMap((f,i)=>f.checkpointing===false?[names[i]]:[])||[];
  const warning=action==='stop'?'This stops all Ray services for this user on this machine. Confirm other users have finished their work.':
    !run?'Only proceed on your trusted LAN after restricting inbound ports. Ray can execute code on participating machines.':
    action==='grid'?gridCount(selection)+' runs with held-out evaluation. Confirm the larger 8,192-token chunk fits every worker.':
    'Remote runs continue on PC 1 if you close the browser. Review the job in Run history.';
  const needsCheck=run&&(!state||blockers.length>0);
  const next=!state?'Inspect cluster':'View machines';
  pending={op:action,node,options:structuredClone(selection),confirm:hosts[node].ip};
  openDialog(title,`<p>${esc(names[node])} · ${esc(hosts[node].ip)}${run?' · '+hosts.length+' GPUs expected':''}</p>
    ${commandBlock(command)}
    <p class="hint">Use Bash on the selected machine. Manual commands save output separately from dashboard history.</p>
    ${previewOnly?'':`<div class="tip">${icon('info')}<span>${esc(warning)}</span></div>
    ${state&&!state.checks.packages&&run?'<p class="error">ML package versions differ or are unknown. Align them before comparing results.</p>':''}
    ${needsCheck?`<p>${!state?'Inspect the cluster before starting a distributed run.':'Resolve '+blockers.map(k=>checks[k][0]).join(', ')+'.'}</p>`:''}
    ${blockers.includes('checkpointing')&&missing.length?`<p class="error">Update the runtime checkout on ${esc(missing.join(', '))}. Open Machines → Settings to select the new path.</p>`:''}
    <div class="actions"><button class="secondary" data-do="close">Cancel</button>
      <button class="${action==='stop'?'danger':'primary'}" data-do="${needsCheck?(state?'machines':'inspect'):'confirm'}">${needsCheck?next:run?'Start '+action:title}</button></div>`}`);
}
function hints(log){
  if(/unrecognized arguments:.*(?:--scheduler|--(?:no-)?verify-finalist)/i.test(log))return 'The selected runtime predates the Trial controls. Inspect Machines and select the optimized runtime on both GPUs.';
  if(/out of memory|OOM kill|memory pressure|memory usage.*threshold/i.test(log))return 'Memory limit reached. Check free -h on the laptop and stage 1 memory. A smaller streamed chunk can help later stages. See the LAN guide.';
  if(/health check|heartbeat|marked dead|unreachable/i.test(log))return 'Check the return path from PC 1, WSL networking and the temporary firewall rule.';
  if(/authenticat|permission denied/i.test(log))return 'Check the dedicated token, SSH key permissions and head address.';
  if(/mismatch|revision/i.test(log))return 'Compare clean Git revisions, package versions and the database manifest on Machines.';
  return '';
}
function resultTable(kind,data){
  const pct=n=>Number.isFinite(n)?(n*100).toFixed(2)+'%':'—';
  const fmt=n=>Number.isFinite(n)?n.toPrecision(5):'—';
  let headings,rows;
  if(kind==='grid'){
    headings=['Method','Target','Seed','Whole MAC ↓','Block MAC ↓','Attn. share shift','Test KL','Test PPL'];
    rows=data.rows.map(r=>[arms[r.arm],pct(r.target),r.seed,pct(r.whole_model_realized),pct(r.target_block_realized),
      pct(r.attention_share_shift),fmt(r.test.kl),fmt(r.test.ppl)]);
  }else if(kind==='trial'){
    headings=['Generations','Target','Whole MAC ↓','Block MAC ↓','Attn. share shift'];
    rows=[[data.generations_run,pct(data.whole_model_target),pct(data.whole_model_realized),pct(data.target_block_realized),pct(data.attention_share_shift)]];
  }else{
    headings=['Candidate','Stage','GPU scores','Fitness spread'];
    rows=data.candidates.map(c=>[c.candidate==='dense'?'Dense':'Uniform fixed rule',c.stage,c.rows.length,fmt(c.spread)]);
  }
  return `<div class="report" tabindex="0"><table><thead><tr>${headings.map(h=>`<th>${h}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(r=>`<tr>${r.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function performanceReport(data){
  const perf=data?.backend?.performance;
  if(!perf?.workers?.length)return '';
  const seconds=x=>Number.isFinite(x)?x.toFixed(2):'--';
  const kl=x=>Number.isFinite(x)?x.toFixed(6):'--';
  const gpu=w=>'#'+w.worker+' '+w.gpu;
  const table=(cols,rows)=>`<div class="report" tabindex="0"><table><thead><tr>${cols.map(c=>`<th>${esc(c)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map(row=>`<tr>${row.map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
  const scores=Object.entries(data.fitness_comparison||{});
  const comparison=scores.length?'<h3>Accepted allocation</h3>'+
    table(['Stage','Search KL','Recheck KL','Absolute gap','Source'],scores.map(([name,r])=>[
      name,kl(r.search),kl(r.verification),kl(r.absolute_delta),r.source])):'';
  return comparison+`<h3>GPU performance / ${esc(data.backend.settings.scheduler)}</h3>
    <p class="hint">Seconds per task by stage. Busy and idle cover evaluation batches only.</p>`+
    table(['GPU','Tasks','Screen','Mid','Final','Busy','Idle'],perf.workers.map(w=>[
      gpu(w),w.tasks,...[0,1,2].map(i=>seconds(w.stages[i])),seconds(w.busy_s),seconds(w.idle_s)]))+
    '<details><summary>Stage times and finalist assignments</summary>'+
    table(['Phase','Stage','Predicted s','Observed s'],perf.batches.map(b=>[
      b.phase,['Screen','Mid','Final'][b.stage],seconds(b.estimated_s),seconds(b.makespan_s)]))+
    table(['Session','GPU','Finalist task','Phase','KL'],perf.workers.flatMap(w=>w.finalists.map(([id,phase,kl])=>[
      w.session,gpu(w),id,phase,kl.toFixed(6)])))+'</details>';
}
function checkpointPanel(job){
  if(!job.checkpointing)return ['trial','grid'].includes(job.kind)?'<p class="hint">This older run has no resumable search state.</p>':'';
  const c=job.checkpoint, o=job.options, active=job.state==='running';
  const label=c?`Saved at generation ${c.generation}${job.kind==='grid'?' &middot; '+esc(c.cell):''}`:
    job.kind==='grid'?'Resume skips completed cells':'Waiting for the first checkpoint';
  return `<section class="checkpoint"><strong>${label}</strong>
    <p class="hint">Save every ${o.every} generations &middot; GPU batch ${o.batch} / ${Math.max(1,o.batch/2)} windows</p>
    ${job.pausing?'<p role="status">Finishing the current generation or evaluation before releasing workers.</p>':
      active?`<div class="actions"><button class="secondary" data-do="tune" data-id="${job.id}">Change settings</button>
      <button class="primary" data-do="pause" data-id="${job.id}">Pause safely</button></div>`:
      job.resumable?`<button class="primary" data-do="resume" data-id="${job.id}">${job.state==='completed'?'Extend trial':'Resume from checkpoint'}</button>`:''}
  </section>`;
}
function manageCheckpoint(job,resume){
  const trial=resume&&job.kind==='trial', gen=job.checkpoint?.generation||0;
  const min=Math.max(1,gen+Number(job.state==='completed'));
  const total=job.state==='completed'?Math.min(200,gen+10):job.options.generations;
  openDialog(resume?'Resume on PC 1':'Change running settings',`
    <p>${esc(jobTitle(job))} &middot; ${esc(hosts[0].ip)}</p>
    ${trial?`<label class="field">Total generations, including ${gen} saved<input type="number" id="newTotal" min="${min}" max="200" value="${total}" required></label>`:''}
    ${checkpointFields(job.options,'new')}
    <p class="hint">${resume?'The cluster is checked again before starting.':'Changes apply at the next generation boundary. A batch change rebuilds the screen cache.'} Batch changes may affect numerical round-off and are recorded in the report.</p>
    <div class="actions"><button class="secondary" data-do="detail" data-id="${job.id}">Back</button>
    <button class="primary" data-do="${resume?'apply-resume':'apply-tune'}" data-id="${job.id}">${resume?'Resume on PC 1':'Apply changes'}</button></div>`);
}
async function detail(id,refresh=false){
  clearTimeout(timer);
  if(!refresh) {
    watching=id;
    openDialog('Run details','<p>Loading the run log…</p><div id="job"></div>',true);
  }
  const {job,log,path,cells=[]}=await api('detail',{id});
  if(!modal.open||watching!==id||!$('#job'))return;
  const active=job.state==='running';
  if(!refresh) $('#job').previousElementSibling.remove();
  const old=$('#log'), pinned=!old||old.scrollHeight-old.scrollTop-old.clientHeight<24, top=old?.scrollTop;
  const hint=hints(log);
  const data=job.state==='completed'?await api('report',{id}):null;
  const results=data&&job.kind!=='probe'?resultTable(job.kind,data)+performanceReport(data):'';
  if(!modal.open||watching!==id||!$('#job'))return;
  $('#job').innerHTML=`<div class="line"><strong>${esc(modes[job.kind])}</strong>${runState(job)}</div>
    <p>${esc(jobTitle(job))} · ${Math.max(0,Math.round((job.ended||Date.now()/1000)-job.started))} s</p>
    ${checkpointPanel(job)}
    ${job.peak?`<p>Peak GPU memory ${job.peak.toFixed(2)} GiB · Maximum fitness spread ${job.spread.toPrecision(3)}</p>`:''}
    ${job.cells?`<p>${job.cells} completed cells. See the summary for held-out test KL and perplexity.</p>`:''}
    ${job.error?`<p class="error">${esc(job.error)}</p>`:''}
    ${hint?`<div class="tip">${icon('info')}<span>${esc(hint)}</span></div>`:''}
    ${job.kind==='grid'?progressView(job,cells):''}
    ${cells.length?`<button class="primary" data-do="snapshot" data-id="${esc(id)}">${data?'View charts and analysis':'Analyze saved cells'} ${icon('arrow')}</button>`:
       data?'<button class="primary" data-do="analyze">View charts and analysis '+icon('arrow')+'</button>':''}
    <div class="line logHead"><h3>Run log</h3><button class="text" data-do="save-log">Save log tail</button></div>
    <pre id="log" tabindex="0">${esc(log||'Waiting for output…')}</pre>
    <p class="hint">${job.kind==='probe'?'Laptop':'PC 1'} · ${esc(path)}</p>
    ${results?'<details class="raw"><summary>Result rows</summary>'+results+'</details>':''}
    <div class="actions"><button class="secondary" data-do="detail" data-id="${id}">${icon('refresh')}Refresh</button>
    ${active?`<button class="danger" data-do="cancel" data-id="${id}">Stop job</button>`:
    job.state==='completed'?`<button class="primary" data-do="report" data-id="${id}">${icon('download')}Download ${job.kind==='grid'?'summary':'report'}</button>`:''}</div>`;
  $('#log').scrollTop=pinned?$('#log').scrollHeight:top;
  if(data&&!cells.length)$('#job [data-do=analyze]').onclick=()=>openAnalysis(data,id);
  jobs=[job,...(jobs||[]).filter(j=>j.id!==id)];
  if(!active||!refresh)render();
  if(active)timer=setTimeout(()=>detail(id,true).catch(error),4000);
}
async function syncHistory(localOnly=false){
  const local=await api('probeJobs');
  jobs=local;
  if(!localOnly){
    try{jobs=[...jobs,...await api('jobs')].sort((a,b)=>b.started-a.started);}
    catch(e){render();throw e;}
  }
  render();
}
async function inspect(){
  state=await api('inspect');
  state.checks.checkpointing=state.facts.every(f=>f.checkpointing===true);
  state.checks.optimized=state.facts.every(f=>f.optimized===true);
  render();
  const count=Object.values(state.checks).filter(Boolean).length;
  const total=Object.keys(checks).length;
  notice(count===total?'All preflight checks passed. Run a GPU compatibility check next.':`${count} of ${total} checks passed. Open Machines for details.`,count===total?'good':'warn');
}
async function dispatch(action,el){
  const i=Number(el.dataset.i||0),id=el.dataset.id;
  switch(action){
    case 'close':modal.close();return;
    case 'dismiss':notice();return;
    case 'settings':settings(i);return;
    case 'guide':guide();return;
    case 'add':settings(2,[...readSettings(),{...hosts[0],ip:'',user:''}]);return;
    case 'remove':settings(0,readSettings().slice(0,2));return;
    case 'workspace':case 'machines':modal.close();location.hash=action;return;
    case 'node':openDialog(names[i],nodeCard(hosts[i],i));return;
    case 'select':{
      const {key,value}=el.dataset;
      if(key==='mode')mode=value;else opts[key]=Number(value);
      $('#config').innerHTML=configuration();
      $(`[data-key="${key}"][data-value="${value}"]`).focus({preventScroll:true});
      return;
    }
    case 'copy':await navigator.clipboard.writeText($('#cmd').textContent);el.textContent='Copied';return;
    case 'command':case 'review':await review(mode,0,action==='command');return;
    case 'start':case 'stop':await review(action,i);return;
    case 'inspect':modal.close();loading(true,'Inspecting SSH, environments and Ray membership…');await inspect();return;
    case 'verify':
      loading(true,'Reading database files on every machine. This may take a minute…');
      notice((await api('verify')).message,'good');return;
    case 'sync':case 'local-history':loading(true,'Retrieving run history…');await syncHistory(action==='local-history');notice();return;
    case 'detail':await detail(id);return;
    case 'resume':case 'tune':
      manageCheckpoint(jobs.find(j=>j.id===id),action==='resume');return;
    case 'pause':case 'apply-resume':case 'apply-tune':{
      const op=action.replace('apply-',''), options={};
      if(op!=='pause'){
        for(const field of dialog.querySelectorAll('input'))if(!field.reportValidity())return;
        options.batch=Number($('#newbatch').value);
        options.every=Number($('#newevery').value);
        if($('#newTotal'))options.generations=Number($('#newTotal').value);
      }
      loading(true,op==='resume'?'Checking the cluster and resuming on PC 1...':'Sending request to PC 1...');
      await api(op,{id,confirm:hosts[0].ip,options});
      notice(op==='resume'?'Resuming on PC 1.':'Request queued for the next safe boundary.','good');
      await detail(id);return;
    }
    case 'cancel':
      if(!window.confirm('Stop immediately? Work since the last checkpoint will be lost. Use Pause safely to save this generation.'))return;
      await api('cancel',{id});await detail(id);return;
    case 'report':{
      const data=await api('report',{id});
      const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
      const a=document.createElement('a');a.href=url;a.download=`evohybrid-${id}.json`;a.click();
      setTimeout(()=>URL.revokeObjectURL(url),5000);return;
    }
    case 'confirm':{
      const {op,...request}=pending;
      modal.close();
      loading(true,op==='probe'?'Starting a local probe…':modes[op]?'Checking the cluster and starting the job…':'Updating Ray on '+names[request.node]+'…');
      const result=await api(op,request);
      if(modes[op]){
        notice(op==='probe'?'Probe started on the laptop.':'Job started on PC 1.','good');
        location.hash='runs';
        await detail(result.id);
      }else{
        state=null;render();
        await inspect();
        notice(result.message,'good');
      }
      return;
    }
    default:return labAction(action,el);
  }
}
document.addEventListener('click',async e=>{
  const el=e.target.closest('[data-do]');
  if(!el||busy)return;
  e.preventDefault();
  try {await dispatch(el.dataset.do,el);}
  catch(err){error(err);}
  finally{loading(false);}
});
document.addEventListener('change',e=>{
  const el=e.target;
  if(el.id==='chunk'){opts.chunk=Number(el.value);$('#config').innerHTML=configuration();$('#chunk').focus({preventScroll:true});}
  if(el.id==='scheduler')opts.scheduler=el.value;
  if(el.id==='verify')opts.verify=el.checked;
  if(['seed','generations','every','batch'].includes(el.id))opts[el.id]=Number(el.value);
  if(el.dataset.option){
    const k=el.dataset.option;
    opts[k]=[...document.querySelectorAll(`[data-option="${k}"]:checked`)].map(x=>k==='targets'?Number(x.value):x.value);
  }
});
dialog.addEventListener('submit',async e=>{
  e.preventDefault();if(busy)return;
  try{
    hosts=await api('save',{hosts:readSettings()});state=null;jobs=null;modal.close();render();
    notice('Settings saved. Inspect the cluster to check these addresses.','good');
  }catch(err){error(err);}
});
modal.addEventListener('close',()=>{clearTimeout(timer);watching=null;});
window.addEventListener('hashchange',()=>{if(hosts.length)render()});
Promise.all([api('settings'),api('catalog')]).then(([data,items])=>{hosts=data;catalog=items;render()}).catch(e=>{page.textContent='Could not load local settings.';error(e)});
