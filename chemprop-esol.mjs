/* Exact RIGR feature input for the bundled Chemprop ESOL graph model. */
const base=new URL('./models/',import.meta.url);
const read=async(name,binary=false)=>{const res=await fetch(new URL(name,base));if(!res.ok)throw Error('Model asset missing: '+name);return binary?new Uint8Array(await res.arrayBuffer()):res.json()};
const nums=Array.from({length:36},(_,i)=>i+1).concat(53),degrees=[0,1,2,3,4,5],hydrogens=[0,1,2,3,4];
function oneHot(x,keys){let a=Array(keys.length+1).fill(0),i=keys.indexOf(x);a[i<0?keys.length:i]=1;return a}
export function graphFeatures(R,smiles,masses){
 if(typeof smiles!=='string'||!smiles.trim()||smiles.length>10000)throw Error('Provide a molecule SMILES');
 let m=R.get_mol(smiles.trim());if(!m||!m.is_valid()){m?.delete();throw Error('Invalid SMILES')}
 try{
  const doc=JSON.parse(m.get_json()),g=doc.molecules[0],defaults=doc.defaults.atom;
  let ats=g.atoms.map(x=>({...defaults,...x})),bonds=g.bonds||[],n=ats.length;
  if(n<2||n>256||!bonds.length||bonds.length>512)throw Error('Bundled model accepts bonded molecules with 2–256 atoms and at most 512 bonds');
  const adj=Array(n).fill(0),directed=[],ringSet=new Set();
  for(const ring of g.extensions?.find(x=>x.name==='rdkitRepresentation')?.atomRings||[])for(let i=0;i<ring.length;i++)ringSet.add([ring[i],ring[(i+1)%ring.length]].sort((a,b)=>a-b).join(':'));
  let E=[];
  for(const b of bonds){const [u,v]=b.atoms;adj[u]++;adj[v]++;directed.push([u,v],[v,u]);let inRing=ringSet.has([u,v].sort((a,b)=>a-b).join(':'))?1:0;E.push([0,inRing],[0,inRing])}
  let V=ats.map((a,i)=>{if(a.isotope||!masses[a.z])throw Error('Isotope-labeled or unrecognized atom not supported by bundled model');return [...oneHot(a.z,nums),...oneHot(adj[i]+a.impHs,degrees),...oneHot(a.impHs,hydrogens),masses[a.z]*.01]});
  const e=directed.length,S=new Float32Array(e*n),D=new Float32Array(n*e),A=new Float32Array(e*e);
  for(let k=0;k<e;k++){let [u,v]=directed[k];S[k*n+u]=1;D[v*e+k]=1}
  for(let i=0;i<e;i++){let [u]=directed[i];for(let j=0;j<e;j++)if(directed[j][1]===u&&j!==(i^1))A[i*e+j]=1}
  let t=(dims,data)=>({type:'float32',dims,data:Array.from(data)});
  return {canonical:m.get_smiles(),V,E,edges:[directed.map(x=>x[0]),directed.map(x=>x[1])],feeds:{V:t([n,V[0].length],V.flat()),E:t([e,2],E.flat()),S:t([e,n],S),D:t([n,e],D),A:t([e,e],A)}}
 }finally{m.delete()}
}
export async function predictESOL(R,input){
 const {runONNX}=await import('./gpu-onnx.mjs');
 const [card,masses,model]=await Promise.all([read('chemprop-esol-rigr.model.json'),read('atomic-masses.json'),read('chemprop-esol-rigr.onnx',true)]);
 const feat=graphFeatures(R,input.smiles,masses);
 const result=await runONNX(model,{model:{...card,sha256:card.model_sha256},feeds:feat.feeds},{provider:input.provider==='webgpu'?'webgpu':'wasm',strict:true});
 let val=result.outputs.logS?.data?.[0];if(!Number.isFinite(val))throw Error('Nonfinite solubility output');
 return {...result,rows:[{compound:feat.canonical,endpoint:'Aqueous logS',prediction:val,unit:'log10 mol/L',test_RMSE:card.test_metrics.rmse_log10_mol_L,test_MAE:card.test_metrics.mae_log10_mol_L}],provenance:card,smiles:feat.canonical,method:'Trained Chemprop RIGR D-MPNN, dense incidence ONNX export, official RDKit WASM graph features. Endpoint-specific; not a complete ADMET or toxicity panel.'}
}
