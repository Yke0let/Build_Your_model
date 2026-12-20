'use strict';
const $=k=>document.getElementById(k),clamp=(v,a,b)=>Math.min(b,Math.max(a,v)),ids=['SI','SM','FI','FM','NI','NM','NE','SE','FE'];
const groups=[['main','Historique intégral'],['pilot','Vidéos en continu'],...Array.from('ABCD',k=>[k,'Cas '+k+' isolé'])];
const units='M1 M2 M3 M4 M5 M6 M10 M12 M15 M20 M30 H1 H2 H3 H4 H6 H8 H12 D1 W1 MN'.split(' ');
const events={WAIT:'◇ Attendre',BUY:'▲ Acheter',SELL:'▼ Vendre',ADD_BUY:'⊕ Renforcer l’achat',ADD_SELL:'⊖ Renforcer la vente',HOLD:'= Conserver',CLOSE_ALL:'× Clôturer',REDUCE:'− Réduire',REVERSE:'⇄ Inverser'};
const eventName=x=>x?.action==='HOLD'&&x?.candidate?'⊘ Ajout refusé':events[x?.action]||x?.action||na;
const reasons={no_signal:'Les variations ne donnent aucun signal commun',not_rearmed:'Le dernier signal reste consommé',not_flat_before:'Liquidation trop récente',budget:'Le choc excéderait le budget',no_probability:'Probabilité indisponible',below_threshold:'La probabilité ne dépasse pas 33 %',new_signal:'Signal réarmé et potentiel suffisant',loss:'Perte nette du panier ≥ 8 000',drawdown:'Repli depuis le meilleur net ≥ 12 000',trailing:'Repli ≥ 8 000',deadline:'Limite de 42 jours atteinte',trend_break:'Rupture opposée du canal de 12 H4',suspended:'Ajouts suspendus jusqu’à la reprise',need_h4:'Nouvelle confirmation H4 requise',need_lower:'La dernière variation sur 15 minutes ne confirme pas',partial:'Allègement de la dernière ligne',single_line:'Une seule ligne ouverte',correction:'Alerte locale, maintien et suspension des ajouts',local:'Alerte locale contre la position',no_new_continuation:'Aucune nouvelle continuation réarmée',spacing:'Espacement inférieur à deux H4',max_lines:'Quatre lignes déjà ouvertes',exposure:'Exposition maximale atteinte',not_winning:'Panier sans gain net',no_edge:'Avantage net indisponible',nonpositive_edge:'Avantage supplémentaire non positif',no_add:'Témoin sans renforcement',resumption:'Reprise après suspension',continuation:'Nouvelle continuation, avantage positif et budget disponible',wait_ordinary:'Attendre un nouveau signal ordinaire',no_opposite:'Aucun signal indépendant dans le sens opposé',independent_signal:'Sens opposé indépendant et potentiel suffisant',gap:'Lacune de cotation',terminal:'Valorisation à la borne',flat:'Témoin sans opération'};
const why=x=>reasons[x]||esc(x)||na;
const incoming=new Map(),cache=new Map();
window.put=(key,content)=>incoming.set(key,content);
async function load(key){
 if(!/^[\w-]+$/.test(key))throw Error('Clé inconnue');
 const script=document.createElement('script');
 script.src='studio/'+key+'.js';
 try{
  await new Promise((ok,no)=>{script.onload=ok;script.onerror=()=>no(Error('Ressource locale indisponible'));document.head.append(script)});
  const b=incoming.get(key), u=Uint8Array.fromBase64?Uint8Array.fromBase64(b):Uint8Array.from(atob(b),c=>c.charCodeAt(0));
  const buffer=await new Response(new Blob([u]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  if(key.startsWith('bar-'))return new Int32Array(buffer);
  return JSON.parse(new TextDecoder().decode(buffer));
 }finally{script.remove();incoming.delete(key)}
}
function get(key){
 const p=cache.get(key)||load(key).catch(e=>{cache.delete(key);throw e});
 cache.delete(key);cache.set(key,p);
 if(cache.size>10)cache.delete(cache.keys().next().value);
 return p;
}
function object(x,r){return Object.fromEntries(x.columns.map((k,i)=>[k,r[i]]))}
function unpack(x){return x.data.map(r=>object(x,r))}
async function journal(name,policy){
 const raw=await get(name+'-'+policy);
 if(!raw.decisions.data)return raw;
 for(let key in raw)raw[key]=unpack(raw[key]);
 return raw;
}
async function shard(k,t){
 const x=await get(k+'-'+Math.floor(t/2592000)),i=x.columns.indexOf('t');
 return x.data.filter(r=>r[i]===t).map(r=>object(x,r))
}
const cut=(a,t)=>a.slice(0,(upper(a,t)+1)*5),sum=(a,k)=>a.reduce((v,x)=>v+(x[k]||0),0);
const one=(a,t)=>{const j=upper(a,t);return j<0?[]:a.slice(j*5,j*5+5)};
const desc=x=>x===1?'▲':x===-1?'▼':'·';
const decks=(a,b)=>'<div class="deck"><div class="stack">'+a+'</div><div class="stack">'+b+'</div></div>';
const title=(a,b,c)=>'<div class="title"><div><div class="eyebrow">'+a+'</div><h1>'+b+'</h1></div><div>'+c+'</div></div>';
const tone=(k,name,v,state)=>btn(name,k,v,v===state?'active':'');
const badge=x=>'<span class="stamp">'+esc(x)+'</span>';
const clock=(tf,t)=>{
 const d=new Date(t*1000);
 return tf==='MN'?Date.UTC(d.getUTCFullYear(),d.getUTCMonth()-1,1)/1000:t-(tf==='W1'?604800:tf==='D1'?86400:+tf.slice(1)*(tf.startsWith('M')?60:3600))
};
const unitBars=async(tf,t=S.t)=>S.mode==='history'?cut(await get('bar-'+tf),t):cut(P.bars[tf],t);
function visibleLines(x,t){return x.lines.filter(z=>z.fill_time<t&&z.exit_time>=t)}
function timeline(book,d){
 const ll=book.lines.filter(l=>l.fill_time<=S.t&&l.exit_time>=S.t-S.zoom*14400);
 if(!ll.length)return hint('Aucune ligne active depuis '+S.zoom+' H4.');
 const w=innerWidth<700?350:710,start=Math.min(S.t-1,...ll.map(l=>l.fill_time)),x=t=>62+(w-125)*(t-start)/(S.t-start);
 return plot(w,35+ll.length*24,ll.map((l,i)=>{
  let y=14+24*i,a=x(l.fill_time),b=x(Math.min(S.t,l.exit_time));
  return target('Ligne '+l.line_id+' · '+utc(l.fill_time),'line',l.line_id,txt(0,y+4,'L'+l.line_id+' '+desc(l.side))+line(a,y,b,y,l.side>0?mint:red,'',6)+txt(a,y-6,l.action.startsWith('ADD')?'⊕':'●')+txt(w-2,y+4,l.exit_time>S.t?'en cours':'× fin','end'))
 }).join('')+txt(0,ll.length*24+30,utc(start))+txt(w,ll.length*24+30,utc(S.t),'end'),'Vie des lignes')
}
function sliders(){
 return row(sel('tf','Unité',units,S.tf),btn('−','zoom',1.4),btn('+','zoom',.7),btn('Intérieur H4','inside'),tone('measure','Règle',1,S.measuring?1:0),btn('Effacer','clear'));
}
async function chart(book,d,compact=false){
 let a=await unitBars(S.tf);
 const t=S.t,z=one(a,t);
 if(S.inside&&S.tf==='M1'){
  const start=t-t%14400-(t%14400?0:14400);
  a=a.slice((upper(a,start)+1)*5);
 }
 if(!z.length)return hint('Pas encore de clôture à cette échelle.');
 const [time,o,h,l,c]=z;
 const marks=book?book.decisions.filter(k=>k.t<=t&&!['WAIT','HOLD'].includes(k.action)).map(k=>[k.t,eventName(k).split(' ')[0]+(k.order_id||''),ink]):[];
 const hv=S.pins.map(([v,p])=>[p,fmt(p),gold,'4 3']);
 if(d?.avg_price)hv.push([d.avg_price,'PRU',ink,'3 3']);
 let s=candles(a,S.tf,t,S.zoom,marks,hv,'candle',null,compact);
 if(!compact){
  s+=smallClock(time,o,h,l,c)+measureInfo();
  if(t%14400&&S.mode==='history'){
   let m=await get('bar-M1'),first=t-t%14400;
   let part=m.slice((upper(m,first)+1)*5,(upper(m,t)+1)*5);
   const n=part.length/5;
   let ok=n===(t-first)/60;
   if(ok){
    const hi=Math.max(...part.filter((_,i)=>i%5===2)),lo=Math.min(...part.filter((_,i)=>i%5===3));
    s+=hint('H4 partielle observée depuis '+utc(first)+' · '+n+' / 240 M1. O '+fmt(part[1]/100)+' H '+fmt(hi/100)+' B '+fmt(lo/100)+' C '+fmt(part.at(-1)/100)+'.');
   }else s+=hint('H4 partielle avec lacune, agrégat désactivé.',true);
  }
 }
 return s;
}
function smallClock(t,o,h,l,c){
 const last=clock(S.tf,t);
 return `<small>Heure graphique supposée et ouverture enregistrée · ${utc(last)} UTC. Disponibilité · ${utc(t)} UTC.</small>`+
 (o?`<div>Ouverture ${fmt(o/100)} · Haut ${fmt(h/100)} · Bas ${fmt(l/100)} · Clôture ${fmt(c/100)}</div>`:hint('Bougie manquante ou incomplète, masquée.',true));
}
function measureInfo(){
 if(!S.measuring&&!S.pins.length)return '';
 const [a,b]=S.pins;
 return hint(!b?'Choisissez deux chandeliers puis le cours à mesurer. '+(a?'Départ · '+fmt(a[1]):''):`Règle · ${utc(a[0])} à ${fmt(a[1])} → ${utc(b[0])} à ${fmt(b[1])}. Variation ${fmt(b[1]-a[1])} sur ${fmt((b[0]-a[0])/14400)} H4.${Math.abs(b[1]-a[1])>16000?' Au-delà de 16 000.':''}`);
}
async function inspect(t){
 const [time,o,h,l,c]=one(await unitBars(S.tf),t);
 if(!o)return modal('Inspection',hint('Bougie non disponible.'));
 const prices=[o,h,l,c];
 modal(S.tf+' · '+utc(time),smallClock(time,o,h,l,c)+stats([['Corps',fmt((c-o)/100)],['Mèche haute',fmt((h-Math.max(o,c))/100)],['Mèche basse',fmt((Math.min(o,c)-l)/100)],['Position',pct(h>l?(c-l)/(h-l):null)]])+
 row(...prices.map((p,i)=>btn('Règle · '+['O','H','B','C'][i],'pin',time+','+p)))+
 (S.mode==='history'?row(btn('Se placer ici','jump',time),btn('Voir les M1','zoomIn',time)):hint('Inspection du préfixe uniquement.')))
}
function metrics(d){
 if(!d)return hint('État non disponible.');
 return stats([['Exposition',fmt(d.exposure)],['Prix moyen',d.exposure?fmt(d.avg_price):'à plat'],['Budget libre',fmt(8000-d.risk_now)],['Frais engagés',fmt(d.fees_open)],['Réalisé',fmt(d.realized)],['Latent',fmt(d.latent)],['Meilleur du panier',fmt(d.peak)],['Repli courant',fmt(d.drawdown)],['Valeur nette',fmt(d.equity)]].map(([k,v])=>[k,v,'ledger',d.t]))
}
function ledger(d,book){
 const ll=book?visibleLines(book,d.t):d.positions;
 const rows=ll.map(l=>[l.line_id,utc(l.fill_time),sign(l.side),fmt(l.entry_price),fmt(l.qty),fmt(l.qty*100),cash(l.qty*(l.side*(d.price-l.entry_price)-100))]);
 let body=hint('État juste avant la décision de '+utc(d.t)+' UTC. Panier '+(d.basket_id||'absent')+'.')+
 table(['Ligne','Entrée','Sens','Prix','Quantité','Frais','Latent'],rows)+
 `<p>Prix moyen = somme des prix × quantités / exposition. Valorisation au cours de ${fmt(d.price)}. Net de ligne = quantité × (sens × variation de prix − 100). Les frais aller-retour sont provisionnés dès le remplissage.</p>
 <p>Réalisé ${fmt(d.realized)} + latent ${fmt(d.latent)} = ${fmt(d.equity)}. Meilleur net du panier ${fmt(d.peak)} moins son net courant donne un repli de ${fmt(d.drawdown)}. Risque courant ${fmt(d.risk_now)} = perte éventuelle du panier + 8 000 × ${fmt(d.exposure)}. Budget résiduel ${fmt(8000-d.risk_now)}.</p>`;
 if(book){const closed=book.lines.filter(l=>l.exit_time<d.t);body+=details('Lignes réalisées · '+fmt(sum(closed,'net')),table(['Ligne','Entrée','Sortie','Brut','Coût','Net'],closed.map(l=>[l.line_id,utc(l.fill_time),utc(l.exit_time),fmt(l.gross),fmt(l.fees),fmt(l.net)]),i=>act('line',closed[i].line_id)))}
 return body
}
function lineDetails(l){
 const b=B.baskets.find(q=>q.basket_id===l.basket_id);
 return `<p>Panier ${l.basket_id} · ${sign(l.side)} · ${fmt(l.qty)} × (${l.side} × (${fmt(l.exit_price)} − ${fmt(l.entry_price)}) − 100) = ${fmt(l.net,4)}.</p>`+
 stats([['Brut',fmt(l.gross)],['Frais',fmt(l.fees)],['Net',fmt(l.net)],['Excursion favorable',fmt(l.mfe)],['Excursion adverse',fmt(l.mae)],['Après la sortie',fmt(l.post_mfe)],['Durée effective',fmt((l.exit_time-l.fill_time)/3600)+' h'],['Gain rendu',fmt(l.given_back)]])+
 hint('Excursions en prix depuis le remplissage. Suivi après sortie sur '+fmt(l.post_minutes)+' minutes disponibles. '+why(l.reason)+'.')+
 row(btn('Décision · '+utc(l.t),'jump',l.t),btn('Entrée · '+utc(l.fill_time),'jump',l.fill_time),btn('Sortie · '+utc(l.exit_time),'jump',l.exit_time))+
 details('Panier et ordres simulés',pre(b)+pre(B.orders.filter(x=>x.order_id===l.order_id||x.order_id===l.exit_order_id)))+pre(l);
}

