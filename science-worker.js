/* Browser-local engines. No native daemon or cloud computation. */
let rdkitPromise,pyPromise,busy=false;
function post(id,type,data){self.postMessage({id,type,...data})}
function progress(id,message,progress=null){post(id,'progress',{message,progress})}
async function getRDKit(){
 rdkitPromise??=(async()=>{importScripts('./vendor/rdkit/RDKit_minimal.js');return initRDKitModule({locateFile:f=>new URL('./vendor/rdkit/'+f,self.location.href).href})})();
 return rdkitPromise
}
async function rdkit(id,input){
 progress(id,'Loading official RDKit WebAssembly',.1);
 let R=await getRDKit(),m;
 try{
  if(typeof input.smiles!=='string'||!input.smiles.trim()||input.smiles.length>100000)throw Error('Enter valid SMILES or InChI');
  progress(id,'Parsing molecule and calculating descriptors',.55);
  m=R.get_mol(input.smiles.trim());if(!m||!m.is_valid())throw Error('RDKit could not parse or sanitize this input');
  let d=JSON.parse(m.get_descriptors()),inchi=m.get_inchi(),smiles=m.get_smiles(),key=R.get_inchikey_for_inchi(inchi),version=R.version(),source='RDKit '+version+' / WebAssembly';
  let values=[['Canonical SMILES',smiles,'—'],['InChI',inchi,'—'],['InChIKey',key,'—'],['Molecular formula',inchi.split('/')[1]||null,'—'],['Molecular weight',d.amw,'g/mol'],['Exact molecular weight',d.exactmw,'Da'],['LogP (Wildman–Crippen)',d.CrippenClogP,'—'],['TPSA',d.tpsa,'Å²'],['HBD',d.NumHBD,'count'],['HBA',d.NumHBA,'count'],['Rotatable bonds',d.NumRotatableBonds,'count'],['Heavy atoms',d.NumHeavyAtoms,'count'],['Aromatic rings',d.NumAromaticRings,'count'],['Fraction sp3',d.FractionCSP3,'—']];
  return {rows:values.map(([property,value,unit])=>({property,value,unit,source})),descriptors:d,identity:{smiles,inchi,inchikey:key,formula:inchi.split('/')[1]||null,mw:d.amw,xlogp:d.CrippenClogP,tpsa:d.tpsa,hbd:d.NumHBD,hba:d.NumHBA,rot:d.NumRotatableBonds,source},depiction_svg:m.get_svg(300,200),provenance:{engine:'RDKit MinimalLib',version,input:input.smiles,backend:'WebAssembly CPU'},method:'Official RDKit descriptors; no experimental property claims.'}
 }finally{m?.delete()}
}
async function pbpk(id,input){
 progress(id,'Loading browser CPython and verified scientific packages',.05);
 pyPromise??=(async()=>{
  const {loadPyodide}=await import('./vendor/pyodide/pyodide.mjs');
  const py=await loadPyodide({indexURL:new URL('./vendor/pyodide/',self.location.href).href,stdout:()=>{},stderr:()=>{}});
  await py.loadPackage(['numpy','scipy'],{messageCallback:m=>progress(id,String(m),.2)});
  for(const f of ['pbpk_equations.py','pbpk_run.py']){
   const r=await fetch(new URL('./python/'+f,self.location.href));if(!r.ok)throw Error('PBPK source unavailable: '+f);py.FS.writeFile('/home/pyodide/'+f,await r.text());
  }
  await py.runPythonAsync('import sys, json, scipy, numpy\nsys.path.insert(0, "/home/pyodide")\nfrom pbpk_run import pbpk');return py;
 })();
 let py=await pyPromise;progress(id,'Solving 17-state PBPK ODE using SciPy LSODA',.65);
 py.globals.set('input_json',JSON.stringify(input));let data=JSON.parse(await py.runPythonAsync('json.dumps(pbpk(json.loads(input_json)), allow_nan=False)'));
 if(input.solubility_source)data.provenance.solubility_source=input.solubility_source;data.provenance.pyodide_version=py.version;data.provenance.scipy_version=py.runPython('scipy.__version__');return data;
}
async function esol(id,input){progress(id,'Loading RDKit graph and bundled trained Chemprop model',.15);const {predictESOL}=await import('./chemprop-esol.mjs');let R=await getRDKit();progress(id,'Featurizing molecule and executing trained D-MPNN',.6);return predictESOL(R,input)}
async function onnx(id,input){
 progress(id,'Loading ONNX model and browser execution provider',.1);
 const {runONNX}=await import('./gpu-onnx.mjs');return runONNX(new Uint8Array(input.modelBytes),input.tensorJSON,{provider:input.provider,strict:input.strict});
}
self.onmessage=async({data})=>{
 const {id,action,input}=data;if(busy){post(id,'error',{message:'Worker busy'});return}
 busy=true;let start=performance.now();
 try{let result=action==='vina'?await (await import('./vina-engine.mjs')).runVina(input,(pct,msg)=>progress(id,msg,pct)):action==='esol'?await esol(id,input):action==='rdkit'?await rdkit(id,input):action==='pbpk'?await pbpk(id,input):action==='onnx'?await onnx(id,input):null;
 if(!result)throw Error('Unsupported browser workflow: '+action);
 let backend=result.metrics?.provider==='webgpu'?'WebGPU':'WebAssembly CPU';
 post(id,'result',{result:{...result,execution:{backend,elapsed_ms:performance.now()-start,completed_at:new Date().toISOString()}},elapsed_ms:performance.now()-start});
 }catch(e){post(id,'error',{message:e?.message||String(e),elapsed_ms:performance.now()-start});rdkitPromise=null;pyPromise=null}
 finally{busy=false}
}
