// Chargement local, décompression et cache adaptés de V3 web/replay.js et V2.2 reader.js.
const $=k=>document.getElementById(k), clamp=(x,a,b)=>Math.max(a,Math.min(b,x));
const incoming=new Map(), cache=new Map();
window.put=(key,encoded)=>incoming.set(key,encoded);
async function load(key,bucket,binary){
 if(!/^[A-Za-z0-9_-]+$/.test(key)||!['prices','grid','model','blind'].includes(bucket))throw Error('Nom de fichier invalide');
 if(cfg.blind&&!S.revealed&&bucket!=='blind')throw Error('Rejeu protégé');
 const script=document.createElement('script');
 script.src='assets/'+bucket+'/'+key+'.js';
 try{
  await new Promise((ok,no)=>{script.onload=ok;script.onerror=()=>no(Error('Bloc local absent · '+key));document.head.append(script)});
  const b=incoming.get(key);
  if(!b)throw Error('Contenu absent · '+key);
  const u=Uint8Array.fromBase64?Uint8Array.fromBase64(b):Uint8Array.from(atob(b),c=>c.charCodeAt(0));
  const raw=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return binary?new Int32Array(raw):JSON.parse(new TextDecoder().decode(raw));
 }finally{script.remove();incoming.delete(key)}
}
function get(key,bucket='model',binary=false){
 const p=cache.get(key)||load(key,bucket,binary).catch(e=>{cache.delete(key);throw e});
 cache.delete(key);cache.set(key,p);if(cache.size>24)cache.delete(cache.keys().next().value);
 return p;
}
const decoded=new WeakMap();
function unpack(q){
 if(!decoded.has(q))decoded.set(q,q.data.map(r=>Object.fromEntries(q.columns.map((k,i)=>[k,r[i]]))));
 return decoded.get(q)
}
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
const na='—',fmt=(x,d=2)=>x==null||!Number.isFinite(+x)?na:(+x).toLocaleString('fr-FR',{maximumFractionDigits:d});
const pct=(x,d=1)=>x==null?na:fmt(x*100,d)+' %', utc=t=>t>0?new Date(t*1000).toISOString().slice(0,16).replace('T',' '):na;
const dir=d=>d>0?'Hausse':d<0?'Baisse':'Deux sens',pdir=d=>d>0?'▲ Hausse':'▼ Baisse';
const range=(lo,hi,fn=pct)=>lo==null||hi==null?na:'['+fn(lo)+' · '+fn(hi)+']';
const yes=b=>b?'oui':'non', sum=(a,k)=>a.reduce((z,x)=>z+Number(x[k]||0),0),unique=x=>[...new Set(x)];
const act=(cmd,v='')=>`data-do="${esc(cmd)}" data-v="${esc(v)}"`, btn=(label,cmd,v='',cls='')=>`<button class="${cls}" ${act(cmd,v)}>${label}</button>`;
const option=(x,v)=>{let [a,b]=Array.isArray(x)?x:[x,x];return `<option value="${esc(a)}" ${String(a)===String(v)?'selected':''}>${esc(b)}</option>`};
const sel=(id,label,options,v=S[id])=>`<label>${label}<select id="${id}">${options.map(x=>option(x,v)).join('')}</select></label>`;
const row=(...xs)=>'<div class="row">'+xs.join('')+'</div>', spread=(a,b)=>'<div class="spread">'+a+b+'</div>';
const tag=s=>'<span class="tag">'+esc(s)+'</span>',card=(title,body,cls='card')=>`<section class="${cls}">${title?'<h2>'+title+'</h2>':''}${body}</section>`;
const grid=(a,b)=>'<div class="grid">'+a+b+'</div>', tiles=xs=>'<div class="tiles">'+xs.join('')+'</div>';
const hint=(x,w=false)=>'<p class="'+(w?'warn':'hint')+'">'+x+'</p>';
const details=(label,html)=>'<details><summary>'+label+'</summary>'+html+'</details>';
const title=(k,t,s='')=>`<div><div class="eyebrow">${k}</div><h1>${t}</h1>${s?'<p class="lead">'+s+'</p>':''}</div>`;
const pre=x=>'<pre>'+esc(typeof x==='string'?x:JSON.stringify(x,null,2))+'</pre>';
const stats=items=>'<div class="stats">'+items.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('')+'</div>';
function table(keys,rows,action){
 if(!rows.length)return hint('Aucune observation dans cette sélection.');
 return '<div class="box"><table><thead><tr>'+keys.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,j)=>'<tr '+(action?'tabindex="0" '+action(j):'')+'>'+r.map(x=>'<td>'+(x??na)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
const source=s=>hint('Source · <span class="mono">'+esc(s)+'</span>');
function modal(t,h){$('dt').textContent=t;$('dc').innerHTML=h;if(!$('drawer').open)$('drawer').showModal();$('drawer').scrollTop=0}
let timer,serial=0;
const S={run:'main',side:1,page:'guide',method:'pilot',family:null,unit:'H4',lower:'M5',upper:'D1',depth:20,offset:0,stop:false,idx:0,step:0,playing:false,revealed:false,caseT:0,note:'',reverse:false,year:0,scope:'full',result:'all',v3:'all',sort:'family',mode:'hl',level:'8000',mov:0,cond:'all',block:56,methodYear:0,scoreSide:0,revealA:false,revealB:false,pair:'opposite_t',origin:'',query:'',branch:'all',target:'y',minutes:20160};
const outcome=y=>y==null||y<0?'Censuré':y===1?'<b class="good">Franchi</b>':'<b class="bad">Non franchi</b>';
const race=y=>({'-1':'Censuré',0:'Expiration',1:'Cible',2:'Adverse',3:'Ambigu'})[y]||na;
const fam=k=>k===-2?'Indisponible':k===-1?'Bruit / inconnu':'Famille '+k;
const timestamps=a=>a.length?utc(a[0].t)+' – '+utc(a.at(-1).t):'Aucune date';
const PATH=['M1','M5','M15','H1','H4','D1','W1','MN'];
const H=[[240,'4 h'],[720,'12 h'],[1440,'24 h'],[4320,'72 h'],[10080,'7 j'],[20160,'14 j'],[40320,'28 j']];
function notify(s){$('status').textContent=s;clearTimeout(notify.timer);notify.timer=setTimeout(()=>$('status').textContent='',3200)}
function zoom(show=true){
 return row(sel('unit','Bougies',cfg.units),sel('depth','Profondeur',[5,10,20,50,100,200]),btn('−','zoom',1),btn('+','zoom',-1),
 btn('←','pan',1),btn('→','pan',-1),btn(S.offset?'Décalage '+S.offset:'Dernière clôture','pan',0),
 show?btn(S.stop?'Masquer le recul':'Recul de 8 000','stop','',S.stop?'active':''):'')
}
const runSelect=()=>sel('run','Périmètre',[['main','Principal'],['wide','Élargi']]);
const sideSelect=()=>sel('side','Sens',[[1,'▲ Hausse'],[-1,'▼ Baisse']]);
function pause(){clearTimeout(timer);S.playing=false}
function remember(){if($('idea'))S.note=$('idea').value}
function download(name,raw){
 const u=URL.createObjectURL(new Blob([raw],{type:'text/plain;charset=utf-8'})),a=document.createElement('a');
 a.download=name;a.href=u;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),5000)
}

