/**
 * OMW WebGPU computational primitives. All physical calculations are explicitly scoped.
 * Native units: nm, ps, dalton, kJ/mol. NoCutoff pair forces; no periodic solvent,
 * constraints, angles, torsions, PME, virtual sites, or biomolecular force-field builder.
 */
const KS=138.935456, WG=64;
const finite=(x,name)=>{if(typeof x!=='number'||!Number.isFinite(x))throw Error('Invalid '+name);return x};
const positive=(x,name)=>{finite(x,name);if(x<=0)throw Error(name+' must be positive');return x};
const v3=(x,name)=>{if(!Array.isArray(x)||x.length!==3)throw Error(name+' must have 3 coordinates');return x.map((v,i)=>finite(v,name+'['+i+']'))};
const exactKeys=(o,allowed,n)=>{if(!o||typeof o!=='object'||Array.isArray(o))throw Error(n+' must be an object');for(const k of Object.keys(o))if(!allowed.includes(k))throw Error('Unsupported '+n+' property: '+k)};
export const PHYSICS_SCOPE='Restricted non-periodic direct Coulomb + Lennard-Jones + harmonic bonds; not an OpenMM platform or a biomolecular production protocol.';
export class GPUCompute {
 static async create(gpu=globalThis.navigator?.gpu){
  if(!gpu)throw Error('WebGPU unavailable. Use a supported browser with hardware acceleration and HTTPS or localhost.');
  const adapter=await gpu.requestAdapter({powerPreference:'high-performance'});
  if(!adapter)throw Error('No WebGPU adapter available.');
  const device=await adapter.requestDevice();
  return new GPUCompute(adapter,device)
 }
 constructor(adapter,device){this.adapter=adapter;this.device=device;this.lost=null;device.lost.then(x=>{this.lost=x.message||x.reason});this.errors=[];device.addEventListener?.('uncapturederror',e=>this.errors.push(e.error.message));}
 describe(){let a=this.adapter.info||{};return {vendor:a.vendor||'not disclosed',architecture:a.architecture||'not disclosed',device:a.device||'not disclosed',description:a.description||'not disclosed',fallback:a.isFallbackAdapter??'not disclosed',maxStorageBufferBindingSize:this.device.limits.maxStorageBufferBindingSize,maxBufferSize:this.device.limits.maxBufferSize,maxComputeWorkgroupsPerDimension:this.device.limits.maxComputeWorkgroupsPerDimension}}
 assert(){if(this.lost)throw Error('WebGPU device lost: '+this.lost);if(this.errors.length)throw Error(this.errors.splice(0).join('; '))}
 buffer(data,flags=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC){let size=data?.byteLength??data;size=Math.max(4,Math.ceil(size/4)*4);if(size>this.device.limits.maxBufferSize)throw Error('Buffer exceeds GPU limit');let b=this.device.createBuffer({size,usage:flags});if(ArrayBuffer.isView(data))this.device.queue.writeBuffer(b,0,data);return b}
 async pipeline(code,entry='main'){this.assert();this.device.pushErrorScope('validation');let result,error;
  try{const m=this.device.createShaderModule({code});const info=await m.getCompilationInfo();const bad=info.messages.filter(x=>x.type==='error');if(bad.length)throw Error(bad.map(x=>x.lineNum+': '+x.message).join('; '));result=await this.device.createComputePipelineAsync({layout:'auto',compute:{module:m,entryPoint:entry}})}catch(e){error=e}
  const validation=await this.device.popErrorScope();if(error)throw error;if(validation)throw Error(validation.message);return result;
 }
 group(pipe,buffers){return this.device.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))})}
 dispatch(enc,pipe,group,n){const work=Math.ceil(n/WG);if(work>this.device.limits.maxComputeWorkgroupsPerDimension)throw Error('Dispatch exceeds device limit');let pass=enc.beginComputePass();pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.dispatchWorkgroups(work);pass.end()}
 async read(buffer,bytes,Type=Float32Array){let dest=this.buffer(bytes,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ);try{let enc=this.device.createCommandEncoder();enc.copyBufferToBuffer(buffer,0,dest,0,bytes);this.device.queue.submit([enc.finish()]);await dest.mapAsync(GPUMapMode.READ);const out=new Type(dest.getMappedRange().slice(0));dest.unmap();this.assert();return out}finally{dest.destroy()}}
 async vectorKernel(code,arrays,outLength,Type=Float32Array){let bs=arrays.map(a=>this.buffer(a)),o=this.buffer(outLength*4);try{let p=await this.pipeline(code),g=this.group(p,[...bs,o]);let e=this.device.createCommandEncoder();this.dispatch(e,p,g,outLength);this.device.queue.submit([e.finish()]);return await this.read(o,outLength*4,Type)}finally{[...bs,o].forEach(x=>x.destroy())}}
 destroy(){this.device.destroy()}
}
const DIST=`
@group(0) @binding(0) var<storage,read> a:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> b:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read_write> o:array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let k=id.x; let nb=arrayLength(&b); if(k>=arrayLength(&o)){return;}
 let i=k/nb;let j=k%nb; o[k]=distance(a[i].xyz,b[j].xyz);
}`;
const pack=(list)=>new Float32Array(list.flatMap(x=>[...x,0]));
export async function contactAnalysis(ctx,input){
 exactKeys(input,['receptor','ligand','threshold_angstrom'],'contact input');let a=input.receptor,b=input.ligand;
 if(!Array.isArray(a)||!Array.isArray(b)||!a.length||!b.length||a.length*b.length>2e6)throw Error('Provide nonempty coordinate arrays with ≤ 2 million pairs');
 a=a.map((x,i)=>v3(x,'receptor '+i));b=b.map((x,i)=>v3(x,'ligand '+i));let cutoff=positive(input.threshold_angstrom??4,'threshold');
 let d=await ctx.vectorKernel(DIST,[pack(a),pack(b)],a.length*b.length),rows=[],count=0,min=Infinity;
 for(let i=0;i<d.length;i++){if(!Number.isFinite(d[i]))throw Error('Nonfinite distance');min=Math.min(min,d[i]);if(d[i]<=cutoff){count++;if(rows.length<10000)rows.push({receptor_atom:Math.floor(i/b.length)+1,ligand_atom:i%b.length+1,distance_angstrom:d[i]})}}
 return {rows,metrics:{receptor_atoms:a.length,ligand_atoms:b.length,contact_pairs:count,minimum_distance_angstrom:min,threshold_angstrom:cutoff,table_truncated:count>rows.length},method:'WebGPU Euclidean distance/contact analysis; not docking, GNINA scoring, or evidence of binding.'}
}
const FORCE=`
struct Pair { nb:vec4<f32>, bond:vec4<f32> };
@group(0) @binding(0) var<storage,read> x:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> pairs:array<Pair>;
@group(0) @binding(2) var<storage,read_write> f:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read_write> fault:atomic<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x; let n=arrayLength(&x);if(i>=n){return;}
 var force=vec3<f32>(0);var e=0.0;
 for(var j=0u;j<n;j++){
  if(i==j){continue;}
  let p=pairs[i*n+j];let sig=p.nb.x;let eps=p.nb.y;let qq=p.nb.z;let k=p.bond.x;let r0=p.bond.y;
  if(eps==0.0 && qq==0.0 && k==0.0){continue;}
  let dr=x[j].xyz-x[i].xyz;let r2=dot(dr,dr);
  if(r2<1e-12){atomicOr(&fault,1u);continue;}
  let r=sqrt(r2);let inv=1.0/r;var de=0.0;
  if(eps!=0.0){let s2=sig*sig/r2;let s6=s2*s2*s2;let s12=s6*s6;
    e+=4.0*eps*(s12-s6);de+=24.0*eps*(s6-2.0*s12)*inv;
  }
  if(qq!=0.0){e+=138.935456*qq*inv;de-=138.935456*qq/r2;}
  if(k!=0.0){let delta=r-r0;e+=0.5*k*delta*delta;de+=k*delta;}
  force+=de*inv*dr;
 }
 f[i]=vec4<f32>(force,e*0.5);
}`;
const DRIFT=`
@group(0) @binding(0) var<storage,read_write> x:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read_write> v:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> f:array<vec4<f32>>;
@group(0) @binding(3) var<storage,read> mass:array<f32>;
@group(0) @binding(4) var<storage,read> dt:array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=arrayLength(&x)||mass[i]==0.0){return;}
 let vv=v[i].xyz+0.5*dt[0]*f[i].xyz/mass[i];
 v[i]=vec4<f32>(vv,0);x[i]=vec4<f32>(x[i].xyz+dt[0]*vv,0);
}`;
const KICK=`
@group(0) @binding(0) var<storage,read_write> v:array<vec4<f32>>;
@group(0) @binding(1) var<storage,read> f:array<vec4<f32>>;
@group(0) @binding(2) var<storage,read> mass:array<f32>;
@group(0) @binding(3) var<storage,read> dt:array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=arrayLength(&v)||mass[i]==0.0){return;}
 v[i]=vec4<f32>(v[i].xyz+0.5*dt[0]*f[i].xyz/mass[i],0);
}`;
export function validateSystem(input){
 exactKeys(input,['atoms','bonds','exceptions','units'],'system');if(input.units!=='nm-ps-kj-mol-dalton')throw Error('System units must be nm-ps-kj-mol-dalton');
 if(!Array.isArray(input.atoms)||input.atoms.length<2||input.atoms.length>1024)throw Error('Provide 2–1024 explicitly parameterized particles');
 let atoms=input.atoms.map((a,i)=>{exactKeys(a,['position','velocity','mass','charge','sigma','epsilon'],'atom '+i);let p=v3(a.position,'position'),v=v3(a.velocity??[0,0,0],'velocity');let m=finite(a.mass,'mass'),s=finite(a.sigma,'sigma'),e=finite(a.epsilon,'epsilon'),q=finite(a.charge,'charge');if(m<0||s<0||e<0)throw Error('Mass, sigma and epsilon must be nonnegative');if(m===0&&v.some(Boolean))throw Error('Fixed particles must have zero velocity');return {position:p,velocity:v,mass:m,sigma:s,epsilon:e,charge:q}});
 let n=atoms.length,mat=new Float32Array(n*n*8),pairs=new Set(),bonds=new Set();
 for(let i=0;i<n;i++)for(let j=i+1;j<n;j++){let a=atoms[i],b=atoms[j];let p=[(a.sigma+b.sigma)/2,Math.sqrt(a.epsilon*b.epsilon),a.charge*b.charge,0,0,0,0,0];mat.set(p,(i*n+j)*8);mat.set(p,(j*n+i)*8)}
 function indices(a,b){if(!Number.isInteger(a)||!Number.isInteger(b)||a<0||b<0||a>=n||b>=n||a===b)throw Error('Invalid pair indices');return [Math.min(a,b),Math.max(a,b)]}
 for(let e of input.exceptions??[]){exactKeys(e,['i','j','sigma','epsilon','chargeprod'],'exception');let [i,j]=indices(e.i,e.j),key=i+','+j;if(pairs.has(key))throw Error('Duplicate exception '+key);pairs.add(key);let s=finite(e.sigma,'exception sigma'),ep=finite(e.epsilon,'exception epsilon'),q=finite(e.chargeprod,'chargeprod');if(s<0||ep<0)throw Error('Negative exception parameter');for(let k of [i*n+j,j*n+i])mat.set([s,ep,q,0],k*8)}
 for(let e of input.bonds??[]){exactKeys(e,['i','j','k','r0'],'bond');let [i,j]=indices(e.i,e.j),key=i+','+j;if(bonds.has(key))throw Error('Duplicate bond '+key);bonds.add(key);let k=finite(e.k,'bond k'),r=finite(e.r0,'bond r0');if(k<0||r<0)throw Error('Negative bond parameter');for(let idx of [i*n+j,j*n+i])mat.set([k,r,0,0],idx*8+4)}
 return {atoms,n,mat}
}
export const exampleSystem={units:'nm-ps-kj-mol-dalton',atoms:[
 {position:[0,0,0],velocity:[0,0.02,0],mass:12,charge:0.2,sigma:0.3,epsilon:0.3},
 {position:[0.16,0,0],velocity:[0,-0.02,0],mass:12,charge:-0.2,sigma:0.3,epsilon:0.3},
 {position:[0.55,0.1,0],velocity:[0,0,0],mass:16,charge:0,sigma:0.32,epsilon:0.6}
],bonds:[{i:0,j:1,k:1200,r0:0.15}],exceptions:[{i:0,j:1,sigma:0,epsilon:0,chargeprod:0}]};
class ForceContext{
 static async create(ctx,system,dt){const s=validateSystem(system);if(s.mat.byteLength>ctx.device.limits.maxStorageBufferBindingSize)throw Error('Pair matrix exceeds GPU storage limit');let x=new ForceContext(ctx,s,dt);try{await x.init();return x}catch(e){x.destroy();throw e}}
 constructor(ctx,s,dt){this.ctx=ctx;this.s=s;this.dt=dt;this.buffers=[]}
 buf(a){let b=this.ctx.buffer(a);this.buffers.push(b);return b}
 async init(){let c=this.ctx,s=this.s;this.x=this.buf(pack(s.atoms.map(a=>a.position)));this.v=this.buf(pack(s.atoms.map(a=>a.velocity)));this.f=this.buf(s.n*16);this.p=this.buf(s.mat);this.m=this.buf(new Float32Array(s.atoms.map(a=>a.mass)));this.t=this.buf(new Float32Array([this.dt]));this.err=this.buf(new Uint32Array([0]));this.fp=await c.pipeline(FORCE);this.fg=c.group(this.fp,[this.x,this.p,this.f,this.err]);this.dp=await c.pipeline(DRIFT);this.dg=c.group(this.dp,[this.x,this.v,this.f,this.m,this.t]);this.kp=await c.pipeline(KICK);this.kg=c.group(this.kp,[this.v,this.f,this.m,this.t]);}
 force(e){this.ctx.dispatch(e,this.fp,this.fg,this.s.n)}
 step(e){this.ctx.dispatch(e,this.dp,this.dg,this.s.n);this.force(e);this.ctx.dispatch(e,this.kp,this.kg,this.s.n)}
 reset(){this.ctx.device.queue.writeBuffer(this.err,0,new Uint32Array([0]))}
 async read(){let c=this.ctx,n=this.s.n;let [x,v,f,err]=await Promise.all([c.read(this.x,n*16),c.read(this.v,n*16),c.read(this.f,n*16),c.read(this.err,4,Uint32Array)]);if(err[0]||[...x,...v,...f].some(a=>!Number.isFinite(a)))throw Error('Overlapping or unstable particles: simulation stopped');let pos=[],vel=[],forces=[],potential=0,kinetic=0;for(let i=0;i<n;i++){pos.push(Array.from(x.slice(i*4,i*4+3)));vel.push(Array.from(v.slice(i*4,i*4+3)));forces.push(Array.from(f.slice(i*4,i*4+3)));potential+=f[i*4+3];kinetic+=0.5*this.s.atoms[i].mass*vel[i].reduce((a,b)=>a+b*b,0)}return {positions_nm:pos,velocities_nm_ps:vel,forces_kj_mol_nm:forces,potential_kj_mol:potential,kinetic_kj_mol:kinetic,total_kj_mol:potential+kinetic}}
 destroy(){this.buffers.forEach(b=>b.destroy())}
}
export async function forceEnergy(ctx,system){let f=await ForceContext.create(ctx,system,.001);try{let e=ctx.device.createCommandEncoder();f.force(e);ctx.device.queue.submit([e.finish()]);return await f.read()}finally{f.destroy()}}
export async function simulate(ctx,system,{steps=100,dt=.001,interval=10,signal,onProgress=()=>{}}={}){
 if(!Number.isInteger(steps)||steps<1||steps>100000||!Number.isInteger(interval)||interval<1||interval>steps||steps/interval>5000)throw Error('Invalid step/report count');positive(dt,'dt');if(dt>.01)throw Error('Time step exceeds 0.01 ps');
 let f=await ForceContext.create(ctx,system,dt),rows=[],frames=[],last;
 try{let e=ctx.device.createCommandEncoder();f.force(e);ctx.device.queue.submit([e.finish()]);let s=await f.read();const record=(t,v)=>{rows.push({step:t,time_ps:t*dt,potential_kj_mol:v.potential_kj_mol,kinetic_kj_mol:v.kinetic_kj_mol,total_kj_mol:v.total_kj_mol});if(frames.length<100)frames.push({step:t,positions_nm:v.positions_nm});last=v};record(0,s);
 for(let count=0;count<steps;){if(signal?.aborted)throw Error('Canceled');let next=Math.min(count+Math.min(100,interval-(count%interval)),steps),e=ctx.device.createCommandEncoder();for(let i=count;i<next;i++)f.step(e);ctx.device.queue.submit([e.finish()]);await ctx.device.queue.onSubmittedWorkDone();count=next;if(count%interval===0||count===steps)record(count,await f.read());onProgress(count/steps,count+' / '+steps+' steps')}
 return {rows,frames,final:last,method:'WebGPU velocity Verlet (NVE); '+PHYSICS_SCOPE,metrics:{steps,dt_ps:dt,energy_drift_kj_mol:last.total_kj_mol-rows[0].total_kj_mol,frame_count:frames.length},units:'nm-ps-kj-mol-dalton'}
 }finally{f.destroy()}
}
export async function relax(ctx,system,{iterations=50,step=.0001,tolerance=1,signal,onProgress=()=>{}}={}){
 if(!Number.isInteger(iterations)||iterations<1||iterations>10000)throw Error('Invalid iteration count');positive(step,'step');positive(tolerance,'force tolerance');let f=await ForceContext.create(ctx,system,.001),rows=[];
 try{const evaluate=async()=>{f.reset();let e=ctx.device.createCommandEncoder();f.force(e);ctx.device.queue.submit([e.finish()]);return await f.read()};let cur=await evaluate();
 for(let i=0;i<=iterations;i++){if(signal?.aborted)throw Error('Canceled');let max=Math.max(...cur.forces_kj_mol_nm.map((v,j)=>f.s.atoms[j].mass===0?0:Math.hypot(...v)));rows.push({iteration:i,potential_kj_mol:cur.potential_kj_mol,max_force_kj_mol_nm:max});onProgress(i/iterations,i+' / '+iterations+' iterations');if(max<=tolerance||i===iterations)break;let accepted=false,trial=step;for(let t=0;t<15;t++){let pos=cur.positions_nm.map((p,j)=>f.s.atoms[j].mass===0?p:p.map((x,k)=>x+trial*cur.forces_kj_mol_nm[j][k]));ctx.device.queue.writeBuffer(f.x,0,pack(pos));try{let cand=await evaluate();if(cand.potential_kj_mol<cur.potential_kj_mol){cur=cand;accepted=true;break}}catch{}trial*=.5}if(!accepted){ctx.device.queue.writeBuffer(f.x,0,pack(cur.positions_nm));break}}
 return {rows,final:cur,metrics:{iterations:rows.length-1,converged:rows.at(-1).max_force_kj_mol_nm<=tolerance,potential_change_kj_mol:cur.potential_kj_mol-rows[0].potential_kj_mol},method:'WebGPU force evaluation + steepest-descent line search; '+PHYSICS_SCOPE}
 }finally{f.destroy()}
}
const EXP=`
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> p:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 if(id.x>=arrayLength(&x)){return;} y[id.x]=exp(-x[id.x]+p[0]);
}`;
const BAR=`
@group(0) @binding(0) var<storage,read> x:array<f32>;
@group(0) @binding(1) var<storage,read> p:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3<u32>){
 let i=id.x;if(i>=arrayLength(&x)){return;}
 var z=x[i]; if(i<u32(p[2])){z=z-p[0]+p[1];}else{z=z+p[0]-p[1];}
 y[i]=1.0/(1.0+exp(clamp(z,-80.0,80.0)));
}`;
export async function freeEnergyAnalysis(ctx,input,{signal,onProgress=()=>{}}={}){
 exactKeys(input,['forward_kj_mol','reverse_kj_mol','temperature_K'],'free energy');let f=input.forward_kj_mol,r=input.reverse_kj_mol??[],temp=positive(input.temperature_K,'temperature'),rt=.00831446261815324*temp;
 if(!Array.isArray(f)||!f.length||!Array.isArray(r)||f.length+r.length>2e6)throw Error('Provide valid work/energy-difference arrays (max 2 million)');
 let a=f.map(x=>finite(x,'forward deltaU')/rt),b=r.map(x=>finite(x,'reverse deltaU')/rt);
 if(a.some(x=>Math.abs(x)>1e5)||b.some(x=>Math.abs(x)>1e5))throw Error('Unreasonable reduced energy values');
 let min=Infinity;for(let x of a)min=Math.min(min,x);
 let w=await ctx.vectorKernel(EXP,[new Float32Array(a),new Float32Array([min])],a.length);
 let sum=w.reduce((s,x)=>s+x,0),sq=w.reduce((s,x)=>s+x*x,0);
 if(!sum||!sq)throw Error('No usable weights');
 let rows=[{estimator:'Forward Zwanzig',delta_g_kj_mol:rt*(min-Math.log(sum/a.length)),n_forward:a.length,n_reverse:0,effective_sample_size:sum*sum/sq}];
 if(b.length){let x=ctx.buffer(new Float32Array([...a,...b])),p=ctx.buffer(new Float32Array([0,Math.log(a.length/b.length),a.length])),y=ctx.buffer((a.length+b.length)*4);
 try{let pipe=await ctx.pipeline(BAR),g=ctx.group(pipe,[x,p,y]);let lo=Infinity,hi=-Infinity;for(let u of a){lo=Math.min(lo,u);hi=Math.max(hi,u)}for(let u of b){lo=Math.min(lo,-u);hi=Math.max(hi,-u)}lo-=100;hi+=100;
 const evalAt=async mid=>{ctx.device.queue.writeBuffer(p,0,new Float32Array([mid,Math.log(a.length/b.length),a.length]));let e=ctx.device.createCommandEncoder();ctx.dispatch(e,pipe,g,a.length+b.length);ctx.device.queue.submit([e.finish()]);let w=await ctx.read(y,(a.length+b.length)*4),l=0,r=0;for(let i=0;i<w.length;i++)i<a.length?l+=w[i]:r+=w[i];return {diff:l-r,overlap:l/a.length+r/b.length}};
 for(let i=0;i<36;i++){if(signal?.aborted)throw Error('Canceled');let m=(lo+hi)/2;let z=await evalAt(m);if(z.diff>0)hi=m;else lo=m;onProgress((i+1)/36,'BAR root iteration '+(i+1))}
 let mid=(lo+hi)/2,q=await evalAt(mid);rows.push({estimator:'BAR',delta_g_kj_mol:mid*rt,n_forward:a.length,n_reverse:b.length,logistic_acceptance_sum:q.overlap,warning:q.overlap<.01?'Poor overlap; estimate unreliable':'Inspect independent samples and convergence'})
 }finally{[x,p,y].forEach(z=>z.destroy())}}
 return {rows,method:'WebGPU exponential/logistic work terms with CPU reduction/root solve. Input must be compatible equilibrium samples; not OpenFE ABFE/RBFE execution.',metrics:{temperature_K:temp,units:'kJ/mol'}}
}
export async function runSelfTests(ctx){
 let tests=[];let add=(name,actual,expected,tol)=>{let err=Math.abs(actual-expected);tests.push({name,actual,expected,absolute_error:err,tolerance:tol,passed:Number.isFinite(actual)&&err<=tol})};
 let d=await contactAnalysis(ctx,{receptor:[[0,0,0],[1,2,3]],ligand:[[3,4,0]],threshold_angstrom:5});add('Geometry distance',d.rows[0].distance_angstrom,5,1e-6);add('Geometry contacts',d.metrics.contact_pairs,2,0);
 let a={units:'nm-ps-kj-mol-dalton',atoms:[{position:[0,0,0],mass:12,charge:0,sigma:.3,epsilon:0},{position:[.2,0,0],mass:12,charge:0,sigma:.3,epsilon:0}],bonds:[{i:0,j:1,k:1000,r0:.15}],exceptions:[]};
 let force=await forceEnergy(ctx,a);add('Harmonic energy',force.potential_kj_mol,1.25,1e-5);add('Harmonic force',force.forces_kj_mol_nm[0][0],50,1e-4);
 let md=await simulate(ctx,a,{steps:100,interval:100,dt:.0005});add('Velocity Verlet energy drift',md.metrics.energy_drift_kj_mol,0,.0002);
 let rel=await relax(ctx,a,{iterations:40,step:.0003,tolerance:.005});add('Relax to equilibrium',rel.final.positions_nm[1][0]-rel.final.positions_nm[0][0],.15,1e-5);
 let fe=await freeEnergyAnalysis(ctx,{forward_kj_mol:[3,3,3],reverse_kj_mol:[-3,-3],temperature_K:300});add('Zwanzig constant work',fe.rows[0].delta_g_kj_mol,3,1e-5);add('BAR constant work',fe.rows[1].delta_g_kj_mol,3,1e-5);
 return {tests,passed:tests.every(t=>t.passed),adapter:ctx.describe()}
}
