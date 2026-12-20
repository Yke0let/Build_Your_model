'use strict';
const $=id=>document.getElementById(id), A='artifacts/v2_16000/audit_attribution/', R='artifacts/v2_16000/research/';
const cache=new Map(), incoming=new Map(), pinned=new Set(['meta','bar-M1']);
window.put=(k,s)=>incoming.set(k,s);
async function unpack(k,T){
 const sc=document.createElement('script');
 sc.src=(k==='meta'||k.startsWith('trades-')?'annex/':/^(edge|draw|prob|factor)-/.test(k)?'links/':'data/')+k+'.js';
 try{
  await new Promise((ok,no)=>{sc.onload=ok;sc.onerror=()=>no(Error('Bloc local absent · '+k));document.head.append(sc)});
  const b=incoming.get(k), u=Uint8Array.fromBase64?Uint8Array.fromBase64(b):Uint8Array.from(atob(b),c=>c.charCodeAt(0));
  const bytes=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  return T?new T(bytes):JSON.parse(new TextDecoder().decode(bytes))
 }finally{sc.remove();incoming.delete(k)}
}
function get(k,T){
 if(!/^[a-z0-9_-]+$/i.test(k))throw Error('Bloc inconnu');
 let p=cache.get(k);cache.delete(k);
 if(!p)p=unpack(k,T).catch(e=>{cache.delete(k);throw e});
 cache.set(k,p);
 if(cache.size>40)for(let v of cache.keys())if(!pinned.has(v)){cache.delete(v);break}
 return p
}
const bar=k=>get('bar-'+k,Int32Array),labels=s=>get('labels-'+s,Int32Array),chunk=i=>Math.floor(i/4096);
const esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const na='non disponible', fmt=(v,d=2)=>v==null||!Number.isFinite(+v)?na:(+v).toLocaleString('fr-FR',{maximumFractionDigits:d}), pct=v=>v==null?na:fmt(100*v)+' %', utc=t=>t>0?new Date(t*1000).toISOString().slice(0,16).replace('T',' '):'—';
const sign=s=>s>0?'▲ Achat':s<0?'▼ Vente':'◇ Neutre', side=s=>s>0?'up':'down', cls=x=>x<0?'bad':x>0?'good':'';
const cash=x=>`<strong class="${cls(x)}">${fmt(x)}</strong>`;
const act=(op,v='')=>`data-do="${op}" data-v="${esc(v)}"`,btn=(txt,op,v='',c='')=>`<button class="${c}" ${act(op,v)}>${txt}</button>`;
const opts=(xs,v)=>xs.map(z=>{const [x,t]=Array.isArray(z)?z:[z,z];return `<option value="${esc(x)}" ${String(x)===String(v)?'selected':''}>${esc(t)}</option>`}).join('');
const sel=(id,l,xs,v)=>`<label>${l}<select id="${id}">${opts(xs,v)}</select></label>`;
const card=(title,body)=>`<section class="card">${title?'<h2>'+title+'</h2>':''}${body}</section>`;
const hint=(t,w=false)=>`<div class="${w?'warnbox':'hint'}">${t}</div>`;
const stats=arr=>'<div class="stats">'+arr.map(([k,v,o,id])=>`<${o?'button '+act(o,id):'div'}><small>${k}</small><b>${v}</b></${o?'button':'div'}>`).join('')+'</div>';
const details=(title,s)=>`<details><summary>${title}</summary>${s}</details>`;
const grid=(a,b)=>`<div class="grid"><div class="stack">${a}</div><div class="stack">${b}</div></div>`;
const row=(...items)=>'<div class="menu">'+items.join('')+'</div>', pre=o=>'<pre>'+esc(typeof o==='string'?o:JSON.stringify(o,null,2))+'</pre>';
function table(headers,rows,action){
 if(!rows.length)return hint('Aucun cas dans cette sélection.');
 return '<div class="box"><table><thead><tr>'+headers.map(k=>'<th>'+k+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr '+(action?'tabindex="0" '+action(i):'')+'>'+r.map(x=>'<td>'+(x??'—')+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'
}
const val=x=>typeof x==='number'?fmt(x,6):x==null?'—':esc(x);
function records(xs,keys,action){
 if(!xs?.length)return hint(na);
 const cols=keys?keys.split(' '):Object.keys(xs[0]);
 return table(cols,xs.map(z=>cols.map(k=>/(?:_time|^start|^end)$/.test(k)&&z[k]>1e9?utc(z[k]):val(z[k]))),action)
}
function modal(title,body){
 const d=$('dialog');d.innerHTML=`<div class="row top"><h2>${esc(title)}</h2><i></i>${btn('+ Idée','notes')}${btn('Fermer ×','close')}</div>${body}`;if(!d.open)d.showModal();d.scrollTop=0
}
function code(mod,fn){
 const f=M.code[mod],line=f?.fn[fn];
 if(!line)return hint('Extrait non disponible · '+esc(mod+'.'+fn));
 const [a,b]=line;
 return details(`${mod}.${fn} · lignes ${a}–${b}`,`<p><code>${f.path}</code> ${btn('Copier','copy',f.path)}</p><small>SHA-256 · ${f.sha}</small><pre>`+f.lines.slice(Math.max(0,a-3),b+2).map((s,i)=>{const n=i+Math.max(1,a-2);return `<span class="${n>=a&&n<=b?'hit':''}">${('    '+n).slice(-4)}  ${esc(s)}</span>`}).join('')+'</pre>')
}
const proof=(path,desc='',cmd='python -m vol25.audit.publish')=>`<small>${desc}</small><p><code>${esc(path)}</code> ${btn('Copier','copy',path)}</p><small>${M.hashes[path]||''} · <code>source scripts/audit/env.sh &amp;&amp; ${cmd}</code></small>`;
const pages={journal:'Journal',replay:'Rejeu',compare:'Sorties & graines',alerts:'Occasions',families:'Motifs',factors:'Calendrier & sens',models:'Modèles',cal:'Calibration',risk:'Risque',control:'Robustesse'};
let M,F,T,B,G,units,token=0,timer,prev=null;
const S={page:'journal',key:'2024-42',name:'consensus',dir:0,group:'all',offset:0,focus:3636,i:3636,blind:true,tf:'H4',sub:'M1',zoom:72,step:1,speed:2,node:5,model:'siamese',metric:'siamese',neighbor:0,way:-1,remove:'',show:false,variant:'fixed_target',k:0,year:0,alert:'',kind:'all',explain:'',rev:false};
const fold=x=>x.year===F.year&&x.seed===F.seed, dir=x=>!S.dir||x.side===S.dir||x.side===side(S.dir);
const book=()=>T.filter(x=>x.name===S.name), subset=()=>book().filter(dir), signal=(i,n=S.name)=>i>=0&&i<F.n?G[F.signals.indexOf(n)*F.n+i]:0;
const stamp=i=>B[5*(F.start+i)], rawTime=g=>B[5*g],clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
function upper(arr,t,stride=5){let a=0,b=arr.length/stride;while(a<b){let j=(a+b)>>1;if(arr[j*stride]<=t)a=j+1;else b=j}return a-1}
function focusTrade(){return T.find(x=>x.decision===S.focus&&x.name===S.name)}
const sources=()=>details("Sources et conventions",proof(F.port+"/trades.parquet","Identifiant année-graine-ligne physique (base 0). Décompte par clôture UTC, centièmes entiers.")+proof(F.base+'/signals.parquet')+code('portfolio_engine','ledger')+code('portfolio_engine','leg'));
function chosen(){
 const matches={common:x=>x.pair_id,unique:x=>!x.pair_id,cross:x=>x.crossed&&!x.realized,won:x=>x.realized,lost:x=>x.net<0};
 return subset().filter(x=>!matches[S.group]||matches[S.group](x))
}
function tradeTable(xs){
 return table(['ID ↗','Décision UTC','Sens','Ouverture','Prix','Franchi','MFE','MAE','Brut','Frais','Net','Sortie','Autre graine'],xs.map(x=>[x.id,utc(x.decision_time),sign(x.side),utc(x.fill_time),fmt(x.entry_price),x.crossed?'◆ Oui':'—',fmt(x.mfe),fmt(x.mae),fmt(x.gross),fmt(x.gross-x.net),cash(x.net),x.reason,x.pair_id||'—']),i=>act('trade',xs[i].id))
}
async function loadFold(){
 F=M.folds[S.key];[T,G]=await Promise.all([get('trades-'+S.key),get('signals-'+S.key,Int8Array)]);
}

