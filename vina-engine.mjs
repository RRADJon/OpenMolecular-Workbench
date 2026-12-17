/* AutoDock Vina 1.2.3, original Webina 1.0.5 WASM. */
import {residueContacts} from './interaction-map.mjs';
const base=new URL('./vendor/webina/',import.meta.url);
function validate(p){
 const out={cpu:Math.max(1,Math.min(4,Number(p.cpu)||1))};
 for(const k of ['center_x','center_y','center_z','size_x','size_y','size_z','exhaustiveness','num_modes','seed']){
  const v=Number(p[k]);if(!Number.isFinite(v))throw Error('Invalid '+k);
  if(k.startsWith('size_')&&(v<=0||v>100))throw Error('Search box sizes must be within 0–100 Å');
  if(['exhaustiveness','num_modes'].includes(k)&&(!Number.isSafeInteger(v)||v<1||v>64))throw Error('Invalid '+k+' (1–64)');
  if(k==='seed'&&(!Number.isSafeInteger(v)||Math.abs(v)>2147483647))throw Error('Invalid signed 32-bit seed');out[k]=v;
 }return out;
}
export async function runVina(input,onProgress){
 if(!self.crossOriginIsolated||typeof SharedArrayBuffer==='undefined')throw Error('Enable threaded docking and reload first.');
 let p=validate(input.parameters||{});
 if(typeof input.receptor!=='string'||!/^\s*(ATOM|HETATM)/m.test(input.receptor)||input.receptor.length>20e6)throw Error('Provide a prepared receptor PDBQT');
 if(!Array.isArray(input.ligands)||!input.ligands.length||input.ligands.length>100)throw Error('Provide 1–100 ligand PDBQT files');
 const {default:factory}=await import('./vendor/webina/vina.1.0.5.js');
 let rows=[],poses=[],logs=[],contacts=[];
 for(let i=0;i<input.ligands.length;i++){
  let l=input.ligands[i];if(typeof l.text!=='string'||l.text.length>2e6||!/^\s*(ATOM|HETATM)/m.test(l.text)||!/^ROOT/m.test(l.text))throw Error('Invalid prepared ligand PDBQT: '+l.name);
  onProgress(i/input.ligands.length,'Docking '+l.name+' ('+(i+1)+'/'+input.ligands.length+')');let start=performance.now();
  let data=await new Promise((resolve,reject)=>{
   let log=[],mod,t=setTimeout(()=>reject(Error('Vina timed out after 30 minutes')),1800000);
   function bad(e){clearTimeout(t);reject(Error(String(e?.message||e)))}
   const cmd=Object.entries(p).flatMap(([k,v])=>['--'+k,String(v)]).concat(['--receptor','/receptor.pdbqt','--ligand','/ligand.pdbqt','--out','/ligand_out.pdbqt']);
   factory({noInitialRun:true,locateFile:f=>new URL(f,base).href,mainScriptUrlOrBlob:new URL('vina.1.0.5.js',base).href,
    preRun:[m=>{m.FS.writeFile('/receptor.pdbqt',input.receptor);m.FS.writeFile('/ligand.pdbqt',l.text);mod=m}],
    print:s=>{log.push(String(s));if(/Performing docking|Computing Vina|Scoring function|Refining|Writing output/i.test(s))onProgress(i/input.ligands.length,String(s))},printErr:s=>log.push(String(s)),onAbort:bad,catchError:bad,
    onExit:code=>{clearTimeout(t);try{if(code!==0)throw Error('Vina exit code '+code+'\n'+log.slice(-12).join('\n'));resolve({text:mod.FS.readFile('/ligand_out.pdbqt',{encoding:'utf8'}),log:log.join('\n')})}catch(e){bad(e)}}})
    .then(m=>{mod=m;m.callMain(cmd)}).catch(bad)
  });
  let hits=[...data.text.matchAll(/REMARK VINA RESULT:\s*([-+0-9.]+)\s+([-+0-9.]+)\s+([-+0-9.]+)/g)];if(!hits.length)throw Error('Vina output contained no scored poses');
  for(let [j,h] of hits.entries())rows.push({ligand:l.name,pose:j+1,affinity_kcal_mol:Number(h[1]),rmsd_lb_A:Number(h[2]),rmsd_ub_A:Number(h[3])});
  poses.push({name:l.name+'.docked.pdbqt',text:data.text,elapsed_ms:performance.now()-start});
  for(const c of residueContacts(input.receptor,data.text))contacts.push({ligand:l.name,pose:1,target:input.target||'Target not specified',receptor:input.receptor_name||'Uploaded receptor',...c,evidence:'Predicted geometric contact; not functional MIE evidence'});
  logs.push({ligand:l.name,stdout:data.log});
 }
 return {rows,poses,logs,contacts,parameters:p,receptor_name:input.receptor_name,method:'AutoDock Vina 1.2.3 via Webina 1.0.5, threaded CPU WebAssembly. Scores are predictions, not measured binding free energies.',provenance:{engine:'Vina',release:'1.2.3',webina:'1.0.5',backend:'WebAssembly CPU',source:'https://git.durrantlab.com/jdurrant/webina',fixture:input.fixture||null}}
}
