import {GPUCompute,contactAnalysis,forceEnergy,simulate,relax,freeEnergyAnalysis,runSelfTests,exampleSystem} from './gpu-core.mjs';
let ctx,running=null,controller;
const send=(id,type,data)=>self.postMessage({id,type,...data});
self.onmessage=async e=>{
 let {id,action,input,options={}}=e.data;
 if(action==='cancel'){if(controller)controller.abort();return}
 if(running!==null){send(id,'error',{message:'Another browser GPU calculation is running.'});return}
 running=id;controller=new AbortController();let start=performance.now(),onProgress=(progress,message)=>send(id,'progress',{progress,message,elapsed_ms:performance.now()-start});
 try{if(!ctx||ctx.lost)ctx=await GPUCompute.create();let result;
 if(action==='detect')result={adapter:ctx.describe(),method:'WebGPU adapter/device acquisition'};
 else if(action==='test')result=await runSelfTests(ctx);
 else if(action==='contacts')result=await contactAnalysis(ctx,input);
 else if(action==='forces')result=await forceEnergy(ctx,input);
 else if(action==='md')result=await simulate(ctx,input,{...options,signal:controller.signal,onProgress});
 else if(action==='relax')result=await relax(ctx,input,{...options,signal:controller.signal,onProgress});
 else if(action==='free-energy')result=await freeEnergyAnalysis(ctx,input,{signal:controller.signal,onProgress});
 else if(action==='onnx'){onProgress(null,'Loading ONNX graph and WebGPU provider');const {runONNX}=await import('./gpu-onnx.mjs');result=await runONNX(new Uint8Array(input.modelBytes),input.tensorJSON,options)}
 else if(action==='onnx-test'){onProgress(null,'Running known matrix model in WebGPU');const {onnxSmokeTest}=await import('./gpu-onnx.mjs');result=await onnxSmokeTest()}
 else throw Error('Unknown GPU task');
 if(controller.signal.aborted)throw Error('Canceled');
 send(id,'result',{result:{...result,execution:{backend:'WebGPU',elapsed_ms:performance.now()-start,adapter:ctx.describe(),completed_at:new Date().toISOString()}},elapsed_ms:performance.now()-start});
 }catch(err){send(id,'error',{message:err?.message||String(err),elapsed_ms:performance.now()-start})}
 finally{running=null;controller=null}
};
