export function parsePDBQT(s){
 const atoms=[];for(const line of s.split(/\r?\n/)){
  if(!(line.startsWith('ATOM  ')||line.startsWith('HETATM')))continue;
  let pos=[30,38,46].map(i=>Number(line.slice(i,i+8).trim()));if(!pos.every(Number.isFinite))continue;
  atoms.push({pos,atom:line.slice(12,16).trim(),residue:line.slice(17,20).trim(),chain:line.slice(21,22).trim(),seq:line.slice(22,27).trim()})
 }return atoms;
}
export function residueContacts(receptor,pose,cutoff=4){
 const r=parsePDBQT(receptor),l=parsePDBQT(pose.split(/^ENDMDL/m)[0]);if(!r.length||!l.length)throw Error('No receptor or ligand atoms available');
 const cell=a=>a.map(x=>Math.floor(x/cutoff)),grid=new Map(),matches=new Map();
 for(const a of r){let k=cell(a.pos).join(',');if(!grid.has(k))grid.set(k,[]);grid.get(k).push(a)}
 for(const b of l){let [cx,cy,cz]=cell(b.pos);for(let x=cx-1;x<=cx+1;x++)for(let y=cy-1;y<=cy+1;y++)for(let z=cz-1;z<=cz+1;z++)for(let a of grid.get([x,y,z].join(','))||[]){
  let d=Math.hypot(...a.pos.map((v,i)=>v-b.pos[i]));if(d>cutoff)continue;
  let k=[a.chain,a.residue,a.seq].join(':'),m=matches.get(k)||{chain:a.chain,residue:a.residue,residue_id:a.seq,min_distance_A:Infinity,atom_pairs:0,receptor_atom:null,ligand_atom:null};
  m.atom_pairs++;if(d<m.min_distance_A){m.min_distance_A=d;m.receptor_atom=a.atom;m.ligand_atom=b.atom}matches.set(k,m)
 }}return [...matches.values()].sort((a,b)=>a.min_distance_A-b.min_distance_A).map(a=>({...a,min_distance_A:+a.min_distance_A.toFixed(3)}))
}
