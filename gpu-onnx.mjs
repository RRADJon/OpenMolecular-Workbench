import * as ort from './vendor/ort/ort.webgpu.min.mjs';
ort.env.wasm.wasmPaths=new URL('./vendor/ort/',import.meta.url).href;
ort.env.wasm.numThreads=1; // no cross-origin isolation requirement for Pages
ort.env.webgpu.powerPreference='high-performance';
const types={float32:Float32Array,float64:Float64Array,int32:Int32Array,uint32:Uint32Array,int64:BigInt64Array,uint64:BigUint64Array,int8:Int8Array,uint8:Uint8Array,bool:Uint8Array,int16:Int16Array,uint16:Uint16Array};
function typed(t){if(!types[t.type]||!Array.isArray(t.dims)||!Array.isArray(t.data))throw Error('Unsupported tensor schema');let n=t.dims.reduce((a,b)=>{if(!Number.isSafeInteger(b)||b<0)throw Error('Invalid dimension');return a*b},1);if(n!==t.data.length||n>10e6)throw Error('Tensor length mismatch or exceeds limit');let vals=t.data.map(v=>{if(t.type==='int64'||t.type==='uint64'){if(typeof v==='number'&&!Number.isSafeInteger(v))throw Error('Unsafe integer; use a decimal string');return BigInt(v)}if(typeof v!=='number'||!Number.isFinite(v))throw Error('Invalid nonfinite tensor value');if(!t.type.startsWith('float')&&!Number.isInteger(v))throw Error('Invalid integer tensor');return v});let a=new types[t.type](vals);for(let i=0;i<a.length;i++)if(typeof a[i]==='bigint'?a[i]!==vals[i]:!Number.isFinite(a[i])||(!t.type.startsWith('float')&&a[i]!==vals[i]))throw Error('Tensor value is outside declared type range');return new ort.Tensor(t.type,a,t.dims)}
export async function runONNX(modelBytes,input,options={}){
 const provider=options.provider==='wasm'?'wasm':'webgpu';
 if(provider==='webgpu'&&!navigator.gpu)throw Error('WebGPU unavailable. Select WebAssembly CPU explicitly.');
 if(!(modelBytes instanceof Uint8Array)||!modelBytes.length||modelBytes.length>512*1024*1024)throw Error('Provide a self-contained ONNX graph under 512 MB');
 if(!input||typeof input.feeds!=='object'||!input.feeds)throw Error('Provide JSON with a feeds object');
 let fingerprint=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',modelBytes)),v=>v.toString(16).padStart(2,'0')).join('');
 if(input.model?.sha256&&input.model.sha256!==fingerprint)throw Error('ONNX file SHA-256 does not match the supplied model metadata');
 let profile=[],session,feeds={},output={};
 ort.env.webgpu.profiling={mode:provider==='webgpu'?'default':'off'};ort.env.webgpu.profiling.ondata=d=>{if(profile.length<1000)profile.push({kernel:String(d.kernelName||d.name||d.opType||'GPU kernel'),startTime:d.startTime??null,endTime:d.endTime??null})};
 try{
  let t0=performance.now();session=await ort.InferenceSession.create(modelBytes,{executionProviders:[provider],graphOptimizationLevel:'all',extra:provider==='webgpu'&&options.strict!==false?{session:{disable_cpu_ep_fallback:'1'}}:{},logSeverityLevel:2});
  for(const n of session.inputNames){if(!Object.hasOwn(input.feeds,n))throw Error('Missing model input '+n);feeds[n]=typed(input.feeds[n])}
  for(const n of Object.keys(input.feeds))if(!session.inputNames.includes(n))throw Error('Unexpected model input '+n);
  let loaded=performance.now(),res=await session.run(feeds),run=performance.now()-loaded;
  for(const [n,t] of Object.entries(res)){let a=await t.getData();if(a.length>1e7)throw Error('Output exceeds import limit');if(Array.from(a).some(x=>typeof x==='number'&&!Number.isFinite(x)))throw Error('Nonfinite model output');output[n]={type:t.type,dims:t.dims,data:Array.from(a,x=>typeof x==='bigint'?x.toString():x)};t.dispose()}
  // Wait for GPU profiling callbacks to settle before reporting.
  if(provider==='webgpu'){await ort.env.webgpu.device?.queue.onSubmittedWorkDone();await new Promise(r=>setTimeout(r,100));}
  if(provider==='webgpu'&&!profile.length)throw Error('No GPU kernel profiling events observed. GPU execution cannot be confirmed on this adapter.');
  let a=provider==='webgpu'?(ort.env.webgpu.adapter?.info||{}):{},modelMeta={...(input.model||{}),sha256:fingerprint};
  let parity=null;
  if(input.reference){
   const atol=input.reference.atol??1e-5,rtol=input.reference.rtol??1e-4;
   if(!Number.isFinite(atol)||!Number.isFinite(rtol)||atol<0||rtol<0)throw Error('Invalid reference tolerances');
   const ref=input.reference.outputs;
   if(!ref||Object.keys(ref).length!==Object.keys(output).length)throw Error('Reference output names do not match model outputs');
   parity={atol,rtol,passed:true,outputs:[]};
   for(const [name,y] of Object.entries(output)){
    const x=ref[name];
    if(!x||JSON.stringify(x.dims)!==JSON.stringify(y.dims)||!Array.isArray(x.data)||x.data.length!==y.data.length)throw Error('Reference output shape mismatch: '+name);
    let max_error=0,passed=true;
    for(let i=0;i<y.data.length;i++){let a=y.data[i],b=x.data[i];if(typeof a==='string'){if(a!==String(b))passed=false;continue}if(typeof b!=='number'||!Number.isFinite(b))throw Error('Invalid numeric reference');let error=Math.abs(a-b);max_error=Math.max(error,max_error);if(error>atol+rtol*Math.abs(b))passed=false}
    parity.outputs.push({name,max_absolute_error:max_error,passed});parity.passed&&=passed;
   }
   if(!parity.passed)throw Error('Export parity failed for the supplied reference inputs: '+JSON.stringify(parity));
  }
  return {outputs:output,rows:Object.entries(output).map(([name,x])=>({output:name,shape:x.dims.join(' × '),type:x.type,values:x.data.slice(0,16).join(', '),total_values:x.data.length})),metrics:{provider,load_ms:loaded-t0,inference_ms:run,profiled_gpu_kernels:profile.length,strict_cpu_fallback_disabled:provider==='webgpu'&&options.strict!==false,adapter:{vendor:a.vendor||'not disclosed',description:a.description||'not disclosed',fallback:a.isFallbackAdapter??'not disclosed'}},profile,model:modelMeta,parity,method:'ONNX Runtime Web 1.22.0 / '+(provider==='webgpu'?'WebGPU (GPU kernels observed)':'WebAssembly CPU (no GPU claim)')+'. Model identity, export parity and endpoint validity depend on supplied artifact.'}
 }finally{for(let t of Object.values(feeds))t.dispose();if(session)await session.release();ort.env.webgpu.profiling.mode='off';ort.env.webgpu.profiling.ondata=undefined}
}
export async function onnxSmokeTest(){
 let r=await fetch(new URL('./fixtures/numerical-smoke.onnx',import.meta.url));if(!r.ok)throw Error('Numerical ONNX fixture unavailable');
 let result=await runONNX(new Uint8Array(await r.arrayBuffer()),{feeds:{x:{type:'float32',dims:[2,3],data:[1,2,3,-1,0,2]}},model:{name:'Numerical smoke test; not QSAR'},reference:{atol:1e-5,rtol:0,outputs:{y:{dims:[2,2],data:[22.5,27.5,9.5,9.5]}}}});
 let got=result.outputs.y.data,expected=[22.5,27.5,9.5,9.5],error=Math.max(...got.map((v,i)=>Math.abs(v-expected[i])));
 if(got.length!==4||error>1e-5)throw Error('ONNX GPU parity failed: '+got.join(', '));
 return {...result,passed:true,expected,max_absolute_error:error}
}
