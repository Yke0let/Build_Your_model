'use strict';
const version='V25-ateliers/3.1',storage='vol25.local.studio.v3.',memory={};
let persistent=true;
function readLocal(k,d){
 try{return JSON.parse(localStorage.getItem(storage+k)||'null')??d}
 catch{persistent=false;return memory[k]??d}
}
function saveLocal(k,v){
 memory[k]=v;
 try{localStorage.setItem(storage+k,JSON.stringify(v))}
 catch{persistent=false}
}
function noteDraft(){
 if($('reason'))Object.assign(S,{draft:$('reason').value,choice:$('choice').value,hesitation:$('hesitation').value,known:$('known').checked});
 if($('idea'))S.idea=$('idea').value
}
function blank(){Object.assign(S,{draft:'',choice:'',hesitation:'',known:false,t0:performance.now(),locked:null,visible:new Set(),edits:0,sights:[]})}
function taint(session){
 const a=readLocal('actions',[]);
 for(let r of a)if(r.session===session){r.eligible=false;r.exploratory=true;r.revealed=true}
 saveLocal('actions',a);
}
function decisionForm(d){
 if(S.locked)return hint('Choix verrouillé · '+esc(S.locked.choice)+' · '+esc(S.locked.reason))+afterLock();
 const last=d.positions.at(-1);
 const can=d.exposure<1&&d.risk_now+2000<=8000&&(!last||d.t-last.fill_time>=28740);
 const actions=d.side?['HOLD',...(can?[d.side>0?'ADD_BUY':'ADD_SELL']:[]),...(d.exposure>.25?['REDUCE']:[]),'CLOSE_ALL']:['WAIT','BUY','SELL'];
 return sel('choice','Choix',[['','Choisir…'],...actions.map(z=>[z,events[z]])],S.choice)+
 `<label>Pourquoi cette action ou cette abstention ?<textarea id="reason" maxlength="1600">${esc(S.draft)}</textarea></label>
 <label>Hésitations<input id="hesitation" value="${esc(S.hesitation)}" maxlength="400"></label>
 <label><input id="known" type="checkbox" ${S.known?'checked':''}> Je connais déjà cette fenêtre</label>`+
 hint(S.mode==='guide'||S.tainted?'Essai exploratoire, exclu des démonstrations.':'Pour conserver la session sans révélation, verrouillez puis terminez en aveugle. Révéler reclasse toute cette session en exploration.')+
 row(btn('Verrouiller ma réponse','lock','','go'),btn('Révéler sans répondre','reveal'))+
 (!persistent?hint('Stockage du navigateur indisponible. Exporter avant de quitter.',true):'');
}
function afterLock(){
 return row(btn('Comparer et révéler','reveal','','go'),...(S.mode==='blind'?[...(S.stepIndex<3?[btn('Décision suivante','nextBlind')]:[]),btn('Terminer sans révéler','finish')]:[]))
}
function lock(){
 const d=stateBefore();
 if(!S.choice||!S.draft.trim()){ $('status').textContent='Sélectionnez une décision et indiquez votre raison.';return false}
 const bars={};
 for(const item of S.sights){
  const a=P.bars[item.tf];if(!a)continue;
  const b=a.slice(Math.max(0,a.length-item.zoom*5));
  if(!bars[item.tf]||bars[item.tf].length<b.length)bars[item.tf]=b;
 }
 if(S.known){taint(S.session);S.tainted=true}
 const eligible=S.mode==='blind'&&!S.known&&!S.tainted&&persistent;
 const record={version,id:crypto.randomUUID(),session:S.session,t:d.t,policy:d.policy,at:new Date().toISOString(),elapsed_ms:Math.round(performance.now()-S.t0),choice:S.choice,reason:S.draft,hesitation:S.hesitation,changes:S.edits,abstention:S.choice==='WAIT',known:S.known,source:S.mode,prestate:d,observed:{bars,views:S.sights,inspections:[...S.visible]},eligible,exploratory:!eligible,revealed:false};
 const all=readLocal('actions',[]);
 all.push(record);
 saveLocal('actions',all);
 S.locked=record;return true;
}
function storeIdea(){
 if(!S.idea?.trim())return;
 const a=readLocal('ideas',[]);
 a.push({version,id:crypto.randomUUID(),at:new Date().toISOString(),t:S.t,scope:S.scope,policy:S.policy,tf:S.tf,body:S.idea.trim(),exploratory:true});
 saveLocal('ideas',a);S.idea='';
}
function notebook(){
 const all=readLocal('actions',[]),notes=readLocal('ideas',[]),ok=all.filter(x=>x.eligible&&!x.exploratory&&!x.revealed);
 const actions=a=>table(['UTC','Réponse','Hésitations','Justification','Durée','Statut'],a.map(r=>[utc(r.t),esc(r.choice),esc(r.hesitation),esc(r.reason),fmt(r.elapsed_ms/1000)+' s',r.eligible?'candidate':'exploration']),i=>act('response',a[i].id));
 return grid(card('Carnet d’idées',`<label>Hypothèse, règle à tester ou observation<textarea id="idea" maxlength="3200">${esc(S.idea)}</textarea></label>`+btn('Enregistrer au curseur','idea','','go')+hint('Le carnet reste séparé des démonstrations. Stockage local du navigateur. Exportez pour une conservation durable.')+
 notes.slice().reverse().map(n=>details(utc(n.t)+' · '+esc(n.policy)+' · '+esc(n.tf),pre(n.body)+btn('Voir sur les prix','jump',n.t))).join('')),
 card('Archive locale',row(btn('JSON versionné','export','json'),btn('CSV','export','csv'),btn('Markdown','export','md'))+
 '<label>Réimport JSON<input type="file" id="import" accept="application/json,.json"></label>'+
 hint('Les imports sont dédupliqués par identifiant et classés en exploration. Aucun entraînement. Un fichier conserve les lignes du panier dans le pré-état et les observations effectivement affichées.')+
 stats([['Idées',notes.length],['Candidatures',ok.length],['Sessions',new Set(ok.map(x=>x.session)).size],['Actions distinctes',new Set(ok.map(x=>x.choice)).size]])+
 hint('IRL humain non évaluable sans audit de provenance et diversité suffisante.'))) +
 card('Réponses en aveugle à vérifier',actions(ok))+card('Réponses exploratoires',actions(all.filter(z=>!ok.includes(z))));
}
async function importNotes(file){
 if(!file||file.size>32000000)throw Error('Fichier absent ou supérieur à 32 Mo');
 const x=JSON.parse(await file.text());
 if(x.version!==version||!Array.isArray(x.actions)||!Array.isArray(x.ideas))throw Error('Format JSON incompatible');
 const result={};
 for(let key of ['actions','ideas']){
  let a=readLocal(key,[]),seen=new Set(a.map(y=>y.id));
  for(let y of x[key]){
   if(!y||y.version!==version||typeof y.id!=='string'||!/^[\w-]{1,80}$/.test(y.id)||!Number.isInteger(y.t)||y.t<1591228860||y.t>1735689540||typeof y[key==='actions'?'reason':'body']!=='string')throw Error('Enregistrement invalide ou hors période');
   if(key==='actions'){
    if(y.prestate?.t!==y.t||!Array.isArray(y.prestate.positions)||y.prestate.positions.some(l=>l.fill_time>y.t||l.t>=l.fill_time))throw Error('Pré-état incohérent');
    for(let [tf,tape] of Object.entries(y.observed?.bars||{}))if(!units.includes(tf)||!Array.isArray(tape)||tape.length%5||tape.some((v,i)=>!Number.isFinite(v)||i%5===0&&(v>y.t||v<1591228860)))throw Error('Barres invalides');
   }
   if(!seen.has(y.id)){a.push({...y,eligible:false,exploratory:true,imported:true});seen.add(y.id)}
  }result[key]=a;
 }
 for(let key in result)saveLocal(key,result[key]);
}
function exportNotes(ext){
 const data={version,actions:readLocal('actions',[]),ideas:readLocal('ideas',[])};
 const q=x=>{let s=String(x??'');return '"'+(/^[\s]*[+=@-]/.test(s)?"'":'')+s.replaceAll('"','""')+'"'};
 const csv=[['version','id','type','utc','politique','réponse','raison','hésitations','éligible','lignes']];let md=['# Volatility 25 · Carnet local','',version];
 for(let k of ['ideas','actions']){
  md.push('','## '+(k==='ideas'?'Idées':'Décisions'));
  for(let x of data[k]){
   csv.push([version,x.id,k,utc(x.t),x.policy,x.choice,x.body||x.reason,x.hesitation,!!x.eligible,JSON.stringify(x.prestate?.positions||[])]);
   md.push('',...['### '+utc(x.t)+' UTC · '+(x.choice||'idée'),'','    '+String(x.body||x.reason).replaceAll('\n','\n    '),x.eligible?'Candidate à vérifier':'Exploratoire']);
  }
 }
 const body={json:JSON.stringify(data,null,2),md:md.join('\n'),csv:'\ufeff'+csv.map(r=>r.map(q).join(',')).join('\r\n')}[ext];
 const a=document.createElement('a'),url=URL.createObjectURL(new Blob([body],{type:'text/plain;charset=utf-8'}));a.href=url;a.download='atelier-vol25-v3.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(url),2000);
}

