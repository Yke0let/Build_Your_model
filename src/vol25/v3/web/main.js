'use strict';
const S={mode:location.hash==='#blind'?'blind':location.hash==='#history'?'history':'guide',scope:'main',policy:'FI',tf:'H4',speed:2,step:14400,zoom:48,measuring:false,pins:[],session:crypto.randomUUID(),tainted:false,stepIndex:0,page:'replay',mark:'A1',at:'closed',seed:42,method:'multi',net:'multi',dir:1,near:'dtw',rank:1,filter:'all',left:'NI',right:'FI',alt:'',swap:false,value:'end_value',offset:0,kind:'all',seq:''};
const stateBefore=()=>P.states?.[S.policy]||P.state;
let M,P,B,guide,timer,playing=false,generation=0,current,loaded=false;
blank();
const pages={replay:'Rejeu',events:'Décisions',switches:'Transitions',compare:'Comparer',models:'Motifs & modèles',learning:'Gestion apprise',book:'Carnet'};
const head=p=>row(sel('scope','Portefeuille',groups,S.scope),sel('policy','Règle',ids,S.policy));
function modal(title,body){
 const d=$('dialog');d.innerHTML=`<div class="top"><h2>${esc(title)}</h2><i></i>${btn('Fermer ×','close')}</div>`+body;
 if(!d.open)d.showModal();
 d.scrollTop=0;
}
function modes(){
 $('modes').innerHTML=[['guide','Les trois vidéos'],['blind','Mode aveugle'],['history','Historique révélé']].map(([k,l])=>tone('mode',l,k,S.mode)).join('');
 $('nav').innerHTML=S.mode==='history'?'<nav class="tabs" aria-label="Vues">'+Object.entries(pages).map(([k,v])=>tone('page',v,k,S.page)).join('')+'</nav>':'';
}
function guideStrip(){
 return '<div class="strip">'+guide.map(m=>tone('mark',m.id+' <small>'+utc(m.pointed).slice(5)+'</small>',m.id,S.mark)).join('')+'</div>';
}
async function masked(){
 const blind=S.mode==='blind';
 if(blind){
  if(S.start==null){
   const seen=readLocal('seen',[]);
   const open=Array.from({length:256},(_,i)=>i).filter(k=>!seen.includes(k));
   const seed=crypto.getRandomValues(new Uint32Array(1))[0];
   S.start=open.length?open[Math.floor(seed/4294967296*open.length)]:seed%256;
   S.tainted=!open.length;saveLocal('seen',[...new Set([...seen,S.start])]);
  }
  P=await get('w'+S.start+'_'+S.stepIndex);
 }else{
  guide=await get('guide');
  current=guide.find(x=>x.id===S.mark);
  P=await get('p'+current[S.at]);
 }
 const d=stateBefore();S.t=d.t;
 if(blind&&readLocal('viewed',[]).includes(S.t)){S.tainted=true;taint(S.session)}
 const ref=P.decisions?.find(x=>x.policy===S.policy);
 const intro=blind?title('Session locale · '+S.policy,utc(S.t)+' UTC',badge('Futur masqué')):title('Vidéo '+current.video+' · '+S.mark+' · futur masqué',utc(S.t)+' UTC',row(sel('policy','Règle',ids,S.policy),tone('at','À l’ouverture','pointed',S.at),tone('at','Après clôture','closed',S.at)));
 const first=blind?hint('Observation à une clôture H4. Seuls les cours disponibles et les positions antérieures du portefeuille FI sont présentés.'):guideStrip()+hint('Repère graphique · '+utc(current.pointed)+'. '+current.comment+'. Horloge vidéo supposée UTC, non certifiée.');
 const second=card('Vue des prix',sliders()+await chart(null,d)+details('Raccourcis et données',hint('Cliquez sur une bougie pour la décomposer. Les créneaux absents restent vides. S1 indisponible, aucune seconde reconstruite. Les unités disponibles partagent la même limite temporelle.')))+
 card('Avant décision · '+sign(d.side),metrics(d)+details('Lignes détenues',ledger(d)));
 const prompts=card('Votre décision',decisionForm(d));
 const decision=ref?card('Lecture du modèle',evidence(ref)):''; 
 S.sights.push({tf:S.tf,zoom:S.zoom,pins:S.pins.slice(),elapsed:Math.round(performance.now()-S.t0)});
 return intro+first+decks(second,decision+prompts);
}
function playback(){
 return row(btn('↤ Début','reset'),btn('−1','step',-1),btn(playing?'Ⅱ Pause':'▷ Lecture','play','','go'),btn('+1','step',1),sel('step','Pas',[[60,'M1'],[14400,'H4']],S.step),sel('speed','Vitesse',[[1,'1×'],[2,'2×'],[5,'5×'],[10,'10×']],S.speed),btn('Décision suivante','next'))+
 row(`<label>UTC<input type="datetime-local" id="goto" value="${utc(S.t).replace(' ','T')}"></label>`,btn('Aller','go'),btn('Décision précédente','prev'),btn('Prochain ordre','nextOrder'));
}
function eventList(){
 const filters={all:['Toutes',()=>true],orders:['Avec ordre',q=>q.order_id],wait:['Abstentions',q=>q.action==='WAIT'],refus:['Ajouts refusés',q=>q.candidate&&!q.action.startsWith('ADD')],add:['Ajouts',q=>q.action.startsWith('ADD')],loss:['Lignes déficitaires',q=>B.lines.some(l=>l.t===q.t&&l.net<0)],badadd:['Ajouts nuisibles',q=>q.action.startsWith('ADD')&&B.lines.some(l=>l.t===q.t&&l.net<0)],missed:['Inversions avortées',q=>q.event==='special'&&q.action==='WAIT'],wrong:['Inversions perdantes',q=>q.action==='REVERSE'&&B.lines.some(l=>l.t===q.t&&l.net<0)],reverse:['Inversions',q=>q.action==='REVERSE'],hold:['Maintiens',q=>q.action==='HOLD'],exit:['Clôtures',q=>q.action==='CLOSE_ALL']};
 const ds=B.decisions.filter(filters[S.kind][1]);
 const rows=xs=>table(['ID','Heure UTC','Panier','Motif','Action','Pourquoi','P','Ordre','Valeur'],xs.map(x=>['D'+x.t,utc(x.t),x.basket_id,x.motif,eventName(x),why(x.reason),pct(x.p),x.order_id,fmt(x.equity)]),i=>act('jump',xs[i].t));
 return card('Toutes les décisions',row(sel('kind','Filtrer',Object.keys(filters).map(k=>[k,filters[k][0]]),S.kind),btn('Près du curseur','focusEvents'))+hint('Cliquez sur une ligne pour revenir à la décision avec ses preuves.')+(ds.length?pagination(ds,rows):hint('Aucun événement de ce type observé pour cette politique.')))+
 card('Lignes simulées',table(['ID','Panier','Sens','Action','Entrée','Sortie','Brut','Frais','Net','Excursion favorable'],B.lines.map(l=>[l.line_id,l.basket_id,sign(l.side),eventName(l),utc(l.fill_time),utc(l.exit_time),fmt(l.gross),fmt(l.fees),cash(l.net),fmt(l.mfe)]),i=>act('line',B.lines[i].line_id)))+
 card('Demandes et exécutions',table(['ID','Signal','Envoi','Exécution','État','Action','Motif','Prix','Frais'],B.orders.map(x=>[x.order_id,utc(x.t),utc(x.send_time),utc(x.fill_time),x.status,eventName(x),why(x.reason),fmt(x.price),fmt(x.fees)]),i=>act('order',B.orders[i].order_id)))+
 card('Comptes journaliers',records(B.daily,'date minutes complete start_value end_value realized latent fees exposure net drawdown',i=>act('jump',B.daily[i].day+86400))+provenance(S.scope,'daily'));
}
function learned(){
 const rows=M.tables.sequences||[];
 if(!rows.length)return hint('Aucune politique séquentielle publiée.');
 const options=[...new Set(rows.map(r=>r.identifier))];
 const key=options.includes(S.seq)?S.seq:options[0];
 const choices=M.tables['choices/'+key]||[];
 const it=choices.find(q=>q.t>=S.t)||choices.at(-1);
 return card('Politiques secondaires · hors grille',hint('Sur une alerte locale isolée, le maintien est retenu si son score dépasse celui de la liquidation. Le choix est masqué aux autres instants. Les scores ne sont pas des probabilités.')+row(sel('seq','Expérience',options,key))+
 (it?stats([['Alerte proche',utc(it.t)],['Score maintien',fmt(it.hold,5)],['Score sortie',fmt(it.close,5)],['Choix',events[it.chosen]]]):hint('Aucune alerte.'))+
 table(['Heure','Pli','Panier','Sens','Maintien','Sortie','Choix'],choices.map(q=>[utc(q.t),q.fold,q.basket_id,sign(q.side),fmt(q.hold,6),fmt(q.close,6),events[q.chosen]]),i=>act('selectTime',choices[i].t))+
 details('Source de cette trajectoire',proof(M.paths['choices/'+key])+code('sequential','apply')+code('sequential','dqn')+code('sequential','ppo')))+
 card('Mesures par année',records(rows,'identifier year alerts held inversions days daily net fees exposure drawdown ledger_error',i=>act('seq',rows[i].identifier)))+
 card('Contrôles complémentaires',details('Scénarios',records(M.tables.controls,'scenario name policy days net trades additions dd exposure fees per_day'))+details('Impulsions multi-échelles',records(M.tables.impulses)));
}
async function replay(d){
 const o=B.orders.find(x=>x.order_id===d?.order_id),z=B.lines.find(l=>l.t===d?.t);
 const pair=B.transitions.find(x=>x.t===d?.t||x.decision_time===d?.t);
 const response=S.locked&&S.locked.t===d?.t?hint('Votre choix verrouillé · '+esc(S.locked.choice)+' · '+esc(S.locked.reason)+'. Modèle · '+eventName(d)+'.'):'';
 let next=await unitBars('H4',d?.t);
 const plus=upper(next,d?.t)+1;
 const all=await get('bar-H4');
 const actual=d?details('Suite réelle après la décision · +12 H4',candles(all,'H4',all[Math.min(plus+11,all.length/5-1)*5],24,[[d.t,'D',gold]],[],'candle')+outcome(d)):'';
 let h=decks(card('',sliders()+await chart(B,d)+actual)+card('Frise des lignes · jusqu’au curseur',timeline(B,d))+
 card('Commandes de lecture',playback()),card('Décision la plus récente',response+(d&&d.t!==S.t?hint('Dernier état de décision à '+utc(d.t)+'. Le graphique avance séparément entre deux décisions.'): '')+evidence(d,B.decisions.findLast(x=>x.t<d?.t))+
 (o?row(btn('Ordre '+o.order_id+' · '+utc(o.fill_time),'order',o.order_id),z?btn('Ligne '+z.line_id,'line',z.line_id):''): '')+row(btn('Détails du motif','page','models'),btn('Comparer','page','compare')))+
 card('Panier et risque à la décision',metrics(d)));
 if(pair)h+=paired(pair,B);
 if(S.scope==='pilot'){
  const m=guide.find(x=>x.closed===S.t||x.pointed===S.t);
  h+=m?await videoFacts(S.videoTag||m.id):card('Repères des trois vidéos',shortcutButtons());
 }
 return h+card('De la règle à l’action',local(d)+details('Expérience V3 · '+S.scope+' / '+S.policy+' · sources',hint('Gel SHA-256 · '+M.gel)+provenance()))
}
async function review(){
 if(!M){
  const [data,src,marks]=await Promise.all([get('data'),get('source'),get('guide')]);
  M=data;M.code=src;guide=marks;
 }
 B=await journal(S.scope,S.policy);
 if(S.t==null)S.t=S.scope==='main'?guide.find(x=>x.id==='B6').closed:B.decisions[0].t;
 S.t=clamp(S.t,B.decisions[0].t,(S.scope.length===1?B.decisions.at(-1).t:B.daily.at(-1).day+86400-60));
 let d=latest(B);
 const viewed=readLocal('viewed',[]);
 if(d&&!viewed.includes(d.t))saveLocal('viewed',[...viewed,d.t]);
 const view={replay:()=>replay(d),events:eventList,switches,compare:comparison,models:()=>models(d),learning:learned,book:notebook};
 return title(pages[S.page]+' · rétrospectif',utc(S.t)+' UTC',head())+
 (S.page==='replay'?'':card('',playback()))+(await view[S.page]());
}
async function draw(){
 const g=++generation; $('status').textContent='';modes();
 const body=await (S.mode==='history'?review():masked());
 if(g!==generation)return;
 $('app').innerHTML=body;
 if(S.mode==='guide')document.querySelector('.strip .active')?.scrollIntoView({block:'nearest',inline:'center'});
 loaded=true;
 if(playing)timer=setTimeout(()=>run('step','1'),1000/S.speed)
}
function pause(){clearTimeout(timer);playing=false}
function jump(t){
 S.t=+t;S.pins=[];S.videoTag='';S.offset=0;
}
function change(k,v){
 if(['tf','step','speed','dir','seed','rank'].includes(k))S[k]=k==='tf'?v:+v;
 else S[k]=v;
 if(['mark','at','policy'].includes(k)&&S.mode==='guide'){blank();S.pins=[]}
 if(['left','right','scope','policy','pair'].includes(k))S.alt='';
 if(k==='scope'){if(v.length===1)S.t=null;S.videoTag=''}
 if(k==='tf')S.inside=false;
 if(k==='near')S.rank=1;
 S.offset=0
}
function navigate(mode){
 if(S.mode==='blind'&&mode==='history')taint(S.session);
 pause();location.replace('#'+mode);location.reload()
}
async function run(op,v=''){
 try{
 if(!loaded||!op)return;
 noteDraft();
 $('status').textContent='';
 if(op!=='step'&&op!=='play')pause();
 if(op==='mode')return navigate(v);
 if(op==='close')return $('dialog').close();
 if($('dialog').open)$('dialog').close();
 if(op==='candle'){S.visible.add(+v);return await inspect(+v)}
 if(op==='cal'){
   const results=M.tables.forecast_fiabilite.filter(x=>x.year===latest(B).fold&&x.seed===S.seed&&x.side===S.dir&&x.method===S.method&&x.subset==='all'&&x.bin===+v);
   return modal('Décile de calibration',results.length?pre(results[0]):hint('Choisissez une méthode dans la liste.'))
 }
 if(op==='peerChart')return modal('Préfixe',hint('Bougie disponible le '+utc(+v)+' UTC. Utilisez le tableau des voisins pour changer la référence.'));
 if(op==='point')return modal('Lecture',hint(esc(v)));
 if(op==='copy'){try{await navigator.clipboard.writeText(v);$('status').textContent='Chemin copié.'}catch{return modal('Chemin local',pre(v))}return}
 if(op==='ledger')return modal('Calcul au grand livre',ledger(S.mode==='history'?latest(B,+v):stateBefore(),S.mode==='history'?B:null));
 if(op==='lock'&&!lock())return;
 if(op==='finish'){
  if(!persistent)exportNotes('json');
  return navigate('blind')
 }
 if(op==='nextBlind'&&S.locked&&S.stepIndex<3){S.stepIndex++;blank()}
 if(op==='reveal'){
  taint(S.session);S.tainted=true;S.scope=S.mode==='guide'?'pilot':'main';S.videoTag=S.mode==='guide'?S.mark:'';S.mode='history';S.page='replay';S.pins=[];history.replaceState(null,'','#history')
 }
 if(op==='pattern')return patternDetail(v);
 if(op==='catalog')return modal('Mouvement historique',pre(M.tables.catalog[v]));
 if(op==='line'){let l=B.lines.find(x=>x.line_id===+v);return modal('Ligne L'+v,lineDetails(l))}
 if(op==='order')return modal('Ordre simulé '+v,pre(B.orders.find(x=>x.order_id===+v)));
 if(op==='imposed'){
  const sample=M.tables.imposed[v];
  const rows=M.tables.imposed_tr?.filter(x=>x.state_id===sample.state_id&&x.branch===sample.branch)||[];
  return modal('État imposé',hint('Intervention manuelle distincte du modèle.',true)+records(rows,'transition_id liquidation_time decision_time motif p threshold risk action reason fill_time net')+pre(sample))
 }
 if(op==='manual')return modal('Scénario imposé',hint('Exploration hors résultats du modèle.',true)+pre(M.tables.manual[v]));
 if(op==='fork'){let [id,k]=v.split('|');return modal('État commun',pre(tabName('divergences').find(x=>x.state_id===id&&x.branch===k)))}
 if(op==='omit'){let [p,t]=v.split('|');return modal('Sans cet ajout',omission(tabName('ablations').find(x=>x.policy===p&&x.t===+t)))}
 if(op==='offset')S.offset=+v;
 if(op==='focusEvents'){S.kind='all';S.offset=50*Math.floor(Math.max(0,B.decisions.findIndex(x=>x.t>=S.t))/50)}
 if(op==='historical'){S.scope='main';jump(v);S.page='replay'}
 if(op==='pointPolicy'){const [p,t]=v.split('|');S.policy=p;jump(t);S.page='replay'}
 if(op==='case'){S.scope='pilot';jump(guide.find(z=>z.id===v).closed);S.videoTag=v;S.page='replay'}
 if(op==='pair'){S[S.swap?'right':'left']=v;S.swap=!S.swap;S.alt='';S.offset=0}
 if(op==='idea')storeIdea();
 if(op==='export')return exportNotes(v);
 if(op==='response')return modal('Réponse',pre(readLocal('actions',[]).find(r=>r.id===v)));
 if(op==='import'){await importNotes(v)}
 if(op==='zoom')S.inside=false;
 if(op==='zoom')S.zoom=clamp(Math.round(S.zoom*+v),8,320);
 if(op==='inside'||op==='zoomIn'){if(op==='zoomIn')jump(v);S.tf='M1';S.inside=true;S.zoom=240;S.page='replay'}
 if(op==='measure')S.measuring=!S.measuring;
 if(op==='pin'){if(S.pins.length===2)S.pins=[];const [t,p]=v.split(',').map(Number);S.pins.push([t,p/100]);S.measuring=true}
 if(op==='clear'){S.pins=[];S.measuring=false}
 if(op==='jump'||op==='selectTime'){jump(v);if(op==='jump')S.page='replay'}
 if(op==='reset')jump(B.decisions[0].t);
 if(op==='step'||op==='play'){
  if(op==='play'){if(playing)pause();else playing=true}
  if(op==='step'){clearTimeout(timer);const next=S.t+S.step*+v;if(next>(S.scope.length===1?B.decisions.at(-1).t:B.daily.at(-1).day+86400-60)||next<B.decisions[0].t)pause();jump(next)}
 }
 if(op==='go'){
  const t=Date.parse($('goto').value+'Z')/1000;
  if(!Number.isFinite(t)||t>1735689540||t<1591228860)throw Error('Heure hors de l’historique admissible.');
  jump(t);
 }
 if(['next','prev','nextOrder'].includes(op)){
  let d=op==='prev'?B.decisions.findLast(q=>q.t<S.t):B.decisions.find(q=>q.t>S.t&&(op!=='nextOrder'||q.order_id));
  if(!d){$('status').textContent='Aucune autre décision dans cette direction.';return}jump(d.t)
 }
 if(['tf','mark','at','page','method','rank','seq'].includes(op)){change(op,v);if(op==='tf'){S.page='replay';S.inside=false}}
 if(op==='change')change(...v);
 if(op==='mark'||op==='at')S.pins=[];
 await draw();
 if(['page','jump','pointPolicy','case','reveal','nextBlind','tf','mark','selectTime'].includes(op))scrollTo(0,0);
 }catch(e){failure(e)}
}
function failure(e){pause();$('status').textContent='Affichage interrompu · '+e.message;console.error(e)}
document.addEventListener('click',e=>{const el=e.target.closest('[data-do]');if(el)run(el.dataset.do,el.dataset.v)});
document.addEventListener('change',e=>{
 const a=e.target;
 if(a.id==='import'){run('import',a.files[0]);return}
 if(a.id==='choice'){S.edits++;return}
 if(a.matches('select'))run('change',[a.id,a.value])
});
document.addEventListener('keydown',e=>{
 if(e.target.matches('input,textarea,select'))return;
 const el=e.target.closest('[data-do]');
 if(el&&!el.matches('button')&&['Enter',' '].includes(e.key)){e.preventDefault();run(el.dataset.do,el.dataset.v);return}
 if(S.mode==='history'&&!$('dialog').open&&!el&&['ArrowRight','ArrowLeft',' '].includes(e.key)){
  e.preventDefault();run(e.key===' '?'play':'step',e.key==='ArrowLeft'?-1:1)
 }
});
window.addEventListener('pageshow',e=>{if(e.persisted)location.reload()});
draw().catch(failure);

