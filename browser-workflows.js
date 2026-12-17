/* Dispatch engine forms directly to browser-local scientific workers. */
const browserEngines=new Set(['rdkit','esol','pbpk','vina','atomjepa','chemprop','openadmet']);
const modelEngines=new Set(['atomjepa','chemprop','openadmet']);
let browserActive=null;
function browserSupported(id){return browserEngines.has(id)&&typeof Worker!=='undefined'&&typeof WebAssembly!=='undefined'}
function browserEngineState(id){if(id==='mie')return 'available';if(!browserSupported(id))return null;if(id==='vina'&&!crossOriginIsolated)return 'isolation required';if(modelEngines.has(id))return 'model artifact required';return 'available'}
function browserEngineForm(id){
 let e=engines[id],state=browserEngineState(id),model=modelEngines.has(id),busy=!!browserActive;
 let desc=id==='esol'?'Bundled trained Chemprop 2.3.1 D-MPNN: predict aqueous logS in log10 mol/L from SMILES. Scaffold-held-out test RMSE 1.034 log units (111 molecules). Research estimate only; no per-compound uncertainty or validated toxicity prediction.':id==='rdkit'?'Official RDKit WebAssembly — calculate identity and descriptors from SMILES or InChI.':id==='pbpk'?'Run the original notebook equations with CPython, NumPy and SciPy LSODA inside your browser. Supply fraction unbound; the inherited model is not clinically validated.':id==='vina'?'AutoDock Vina 1.2.3 via Webina, CPU WebAssembly, with prepared PDBQT inputs.':'Run a compatible exported ONNX model with exact input tensors. No trained '+e.name+' checkpoint is bundled; this is model execution, not automatic SMILES-to-prediction.';
 let fields=model?'':(e.fields||[]).map(f=>field(id,f)).join('');
 let filefields=model?'<label class="field filebox">Self-contained exported ONNX model<input name="model" type="file" accept=".onnx" required></label><label class="field filebox">Exact model input tensor JSON<input name="tensor" type="file" accept=".json" required></label><label class="field">Execution device<select name="provider"><option value="wasm">CPU (WebAssembly)</option><option value="webgpu">WebGPU (strict, no silent fallback)</option></select></label>':(e.files||[]).map(([n,t,accept,m])=>'<label class="field filebox">'+esc(t)+'<input name="'+n+'" type="file" accept="'+accept+'" '+(m?'multiple ':'')+'required></label>').join('');
 if(id==='vina')fields+='<label class="field">Target identifier (optional)<input name="target" placeholder="UniProt accession or protein name"></label><label class="field">CPU threads (1–4)<input name="cpu" type="number" min="1" max="4" value="1"></label>';
 let controls=(id==='vina'&&!crossOriginIsolated?btn('Enable threaded browser docking','isolate','primary'):'')+(id==='vina'?btn('Run published Vina benchmark','vina-example'):id==='pbpk'?btn('Use current RDKit LogP','pbpk-logp')+btn('Use predicted ESOL solubility','pbpk-esol'):'');
 let monitor=browserActive?.engine===id?'<div class="notice"><b data-live-job>'+esc(browserActive.message)+'</b> · <span data-browser-elapsed></span><div class="bar"><span data-browser-progress style="width:'+Math.round((browserActive.progress||0)*100)+'%"></span></div>'+btn('Cancel calculation','browser-cancel')+'</div>':'';
 return card(e.name,'<p>'+esc(desc)+'</p><div class="toolbar">'+status(state)+'<span class="fine">Browser-local '+(model||id==='esol'?'CPU / WebGPU':'WebAssembly CPU')+'</span></div>'+monitor+(id==='vina'&&!crossOriginIsolated?'<div class="notice warn">Vina needs shared WebAssembly memory. Enable same-origin isolation once; the page reloads. No local server or cloud computation is used.</div>':'')+'<form data-engine="'+id+'"><div class="formgrid">'+fields+filefields+'</div><div class="toolbar"><button class="primary" type="submit" '+(busy||id==='vina'&&!crossOriginIsolated?'disabled':'')+'>'+esc(model?'Run exported model':'Run '+e.name)+'</button>'+controls+'</div></form>')
}
function selectBrowserGpu(task){gpuUI.task=task;gpuUI.input='';go('gpu');loadGPUExample()}
async function enableIsolation(){
 if(crossOriginIsolated)return toast('Browser isolation enabled');
 if(!isSecureContext||!navigator.serviceWorker)return toast('Secure origin and service worker support required');
 if(browserActive||gpuUI.job)return toast('Wait for active calculation before reloading');
 try{
  toast('Activating same-origin isolation for Vina…');sessionStorage.setItem('omw-return-page','docking');
  await navigator.serviceWorker.register('./isolate-sw.js');await navigator.serviceWorker.ready;
  if(!navigator.serviceWorker.controller)await new Promise((res,rej)=>{const t=setTimeout(()=>rej(Error('Activation timed out; reload manually')),12000);navigator.serviceWorker.addEventListener('controllerchange',()=>{clearTimeout(t);res()},{once:true})});
  location.reload();
 }catch(e){toast('Could not enable shared browser memory: '+e.message)}
}
async function vinaBenchmark(){
 if(!crossOriginIsolated){await enableIsolation();return}
 const p={center_x:7.48497143,center_y:43.97488571,center_z:62.17711429,size_x:20,size_y:20,size_z:20,exhaustiveness:1,num_modes:3,seed:123456789,cpu:1};
 try{
  let [r,l]=await Promise.all(['2P16_receptor_factor-Xa.pdbqt','2P16_ligand_apixaban.pdbqt'].map(async n=>{let a=await fetch('./fixtures/vina/'+n);if(!a.ok)throw Error('Missing benchmark '+n);return a.text()}));
  startBrowserJob('vina','vina',{receptor:r,receptor_name:'2P16_receptor_factor-Xa.pdbqt',ligands:[{name:'2P16_ligand_apixaban',text:l}],parameters:p,target:'Human coagulation factor Xa (2P16)',fixture:'Webina official 2P16 benchmark; reduced exhaustiveness 1, 3 modes'});
 }catch(e){toast(e.message)}
}
async function submitBrowserJob(form){
 let id=form.dataset.engine,fd=new FormData(form),p=paramsFrom(form);if(browserActive)return toast('A browser job is already active');
 try{
  if(modelEngines.has(id)){
   let m=fd.get('model'),t=fd.get('tensor');if(!m?.size||!t?.size)throw Error('Supply ONNX model and matching input tensor JSON');
   if(m.size>512*1024*1024||t.size>50*1024*1024)throw Error('Input exceeds file limits');
   let tensorJSON=JSON.parse(await t.text());if(!tensorJSON.model?.name||!tensorJSON.model?.endpoint)throw Error('Tensor JSON must contain model.name and model.endpoint');
   return startBrowserJob(id,'onnx',{modelBytes:await m.arrayBuffer(),tensorJSON,provider:p.provider,strict:true});
  }
  if(id==='vina'){
   if(!crossOriginIsolated)throw Error('Enable threaded browser docking first');let r=fd.get('receptor'),ls=fd.getAll('ligands');
   if(!r?.size||!ls.length||ls.some(l=>!l.size))throw Error('Supply receptor and prepared ligand file(s)');
   if(r.size>20e6||ls.length>100||ls.some(l=>l.size>2e6))throw Error('Input exceeds receptor/ligand limits');
   return startBrowserJob(id,id,{receptor:await r.text(),receptor_name:r.name,ligands:await Promise.all(ls.map(async l=>({name:l.name,text:await l.text()}))),parameters:p,target:p.target});
  }if(id==='pbpk'&&drafts.pbpk?.solubility_source&&Number(drafts.pbpk.solubility_source_value)===p.solubility&&drafts.pbpk.solubility_source_smiles===project.compound?.smiles)p.solubility_source=drafts.pbpk.solubility_source;return startBrowserJob(id,id,p)
 }catch(e){toast('Cannot start: '+e.message)}
}
function startBrowserJob(engine,action,input){
 if(browserActive||gpuUI.job){toast('A browser calculation is already running');return Promise.resolve(null)}
 const id=crypto.randomUUID(),started=new Date().toISOString(),j={id,engine,status:'running',backend:'Browser',created:started,started,log:'Starting '+engines[engine].name+' in this browser\n',artifacts:[]};
 let worker=new Worker(new URL('./science-worker.js',document.baseURI));
 project.jobs.push(j);browserActive={engine,id,worker,job:j,message:'Initializing runtime',progress:0};project.events.push({time:started,message:j.log.trim()});save();render();
 return new Promise(resolve=>{
  let resolved=false;
  const finish=(status,msg,result)=>{
   if(resolved)return;resolved=true;if(!browserActive||browserActive.id!==id){resolve(null);return}
   Object.assign(j,{status,finished:new Date().toISOString(),log:j.log+msg,error:status==='failed'?msg:undefined});
   if(result){
    j.backend=result.execution?.backend||'Browser';addResult(engine,engines[engine].name+' browser result',result,result.execution?.backend||'Browser-local');
    if(engine==='rdkit'&&project.compound?.smiles?.trim()===input.smiles?.trim()){let {xlogp,...identity}=result.identity;project.compound={...project.compound,...identity,rdkit_logp:xlogp,descriptor_source:identity.source,source:project.compound.cid?project.compound.source:identity.source}}
    if(engine==='pbpk'&&result.metrics)addResult('pbpk_metrics','PBPK scenario metrics',result.metrics,'SciPy LSODA / WebAssembly');
    if(engine==='vina'&&result.contacts?.length)addResult('mie_contact','Docking-derived structural contacts',{rows:result.contacts,method:'4 Å geometric receptor residue contacts for first docked pose; not functional MIE evidence.'},'Vina geometric analysis');
    if(engine==='vina')for(let pose of result.poses)addResult('structure',pose.name,{text:pose.text,format:'pdbqt',source:'AutoDock Vina output',elapsed_ms:pose.elapsed_ms},'AutoDock Vina browser')
   }
   project.events.push({time:j.finished,message:engines[engine].name+': '+msg});worker.terminate();browserActive=null;save();render();toast(msg);resolve(result||null)
  };
  browserActive.finish=finish;
  worker.onmessage=({data:m})=>{if(m.id!==id)return;if(m.type==='progress'){browserActive.message=m.message;browserActive.progress=m.progress;j.log+=m.message+'\n';save();let el=document.querySelector('[data-live-job]');if(el)el.textContent=m.message;else if(page==='execution')render();return}if(m.type==='error')finish('failed',m.message);if(m.type==='result')finish('completed',engines[engine].name+' calculation finished',m.result)};
  worker.onerror=e=>finish('failed',e.message||'Browser worker failed');worker.postMessage({id,action,input},input?.modelBytes?[input.modelBytes]:[])
 })
}
function cancelBrowserJob(){if(browserActive)browserActive.finish('canceled','Calculation canceled; partial output not retained')}
function updateBrowserElapsed(){if(browserActive){document.querySelectorAll('[data-browser-elapsed]').forEach(el=>el.textContent=duration(Date.now()-Date.parse(browserActive.job.started)));document.querySelectorAll('[data-live-job]').forEach(el=>el.textContent=browserActive.message);document.querySelectorAll('[data-browser-progress]').forEach(el=>el.style.width=Math.round((browserActive.progress||0)*100)+'%')}}
