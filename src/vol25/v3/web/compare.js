'use strict';
const labelVariant={'calendar-FI':'Calendrier','resume-FI':'Reprise seule','winning-FI':'Panier gagnant','trailing-FI':'Stop suiveur','reduce-FI':'Réduction','h4-FI':'Confirmation H4','lower-FI':'Confirmation inférieure','delay-FI':'Attente avant inversion','unfiltered-FI':'Sans filtre inverse','flat-FI':'Abstention'};
const roles=p=>({S:'Strict',F:'Flexible',N:'Sans ajout'})[p[0]]+' / '+({I:'Inversion conditionnelle',M:'Maintien',E:'Attente'})[p[1]];
const tabName=k=>M.tables[S.scope+k]||[];
const latest=(book,t=S.t)=>book.decisions.findLast(z=>z.t<=t);
function pagination(rows,draw){
 const i=S.offset=clamp(S.offset,0,Math.max(0,Math.ceil(rows.length/50)*50-50));
 return row(btn('←','offset',i-50),fmt(i+1)+' – '+fmt(Math.min(i+50,rows.length))+' / '+fmt(rows.length),btn('→','offset',i+50))+draw(rows.slice(i,i+50));
}
function diff(a,b){
 const times=new Map(b.decisions.map(z=>[z.t,z]));
 let deltas=[];
 for(let x of a.decisions){
  let y=times.get(x.t);
  if(!y||y.action!==x.action)deltas.push([x.t,x,y]);
  times.delete(x.t)
 }
 for(let [t,y] of times)deltas.push([t,null,y]);
 return deltas.sort((a,b)=>a[0]-b[0]);
}
function matrix(key){
 const totals=M.totals[key];
 const cells=ps=>ps.map(p=>{
  const x=totals[p];
  let place=p===S.left?'Gauche':p===S.right?'Droite':'Choisir';
  return x?`<button class="${place==='Choisir'?'':'selected'}" ${act('pair',p)}><div>${place} · ${p}</div><b>${cash(x.net)}</b><small>${roles(p)}</small><small>Repli ${fmt(x.dd)}<br>Exposition ${fmt(x.exposure)}<br>Coûts ${fmt(x.fees)}</small></button>`:hint('Politique '+p+' indisponible');
 }).join('');
 return `<p>Valeur nette sur la trajectoire, pire repli et quantité × minutes. Le prochain clic change le côté ${S.swap?'droit':'gauche'}.</p><div class="matrix">${cells(ids.slice(0,4))}</div>`+details('Cinq témoins','<div class="matrix">'+cells(ids.slice(4))+'</div>');
}
async function comparison(){
 const page=S.scope,alt=S.alt||page;
 const [a,b]=await Promise.all([journal(page,S.left),journal(alt,S.alt?'FI':S.right)]);
 const left=S.left,right=S.alt?labelVariant[S.alt]:S.right;
 let ds=diff(a,b),first=ds[0];
 let aa=latest(a),bb=latest(b),totals=M.totals[page][left],second=M.totals[alt][S.alt?'FI':S.right];
 const series=(book,k,c,d='')=>({name:k,c,d,pts:book.daily.map((r,i)=>[i,r[S.value],'jump',r.day+86400,utc(r.day)+' · '+fmt(r[S.value])])});
 const curves=graph([series(a,left,ink),series(b,right,mint,'6 2')],{title:'Courbes appariées',xname:'Jours depuis '+a.daily[0].date,mark:(S.t-a.daily[0].day)/86400});
 const differing=first?hint(`${fmt(ds.length)} occasions avec des actions différentes sur ${new Set(ds.map(z=>Math.floor(z[0]/86400))).size} jours. Premier écart · ${utc(first[0])}. ${left} · ${eventName(first[1])}, ${why(first[1]?.reason)}. ${right} · ${eventName(first[2])}, ${why(first[2]?.reason)}.`)+btn('Aller à la première différence','selectTime',first[0]):hint('Aucune divergence d’action. Effet non identifiable.');
 const chartAt=async(book,d,k)=>card(k,(await chart(book,d,true))+(d?`<p>${utc(d.t)} · <strong>${eventName(d)}</strong>. ${why(d.reason)}.</p>`+stats([['Valeur',fmt(d.equity)],['Exposition',fmt(d.exposure)],['Coûts ouverts',fmt(d.fees_open)],['Risque projeté',fmt(d.risk)]])+details('État exact',pre(d)):hint('Aucune décision antérieure.')));
 const chooser=row(sel('left','Gauche',ids,S.left),sel('right','Droite',ids,S.right),...(page==='main'?[sel('alt','Essai à droite',[['','Aucun'],...M.variants.map(k=>[k,labelVariant[k]||k])],S.alt)]:[]));
 const dsTable=rows=>table(['Heure',left,'Pourquoi',right,'Pourquoi'],rows.map(([t,x,y])=>[utc(t),eventName(x),why(x?.reason),eventName(y),why(y?.reason)]),i=>act('selectTime',rows[i][0]));
 return decks(card('Deux choix sur les mêmes prix',chooser+(S.alt?hint('Comparaison exploratoire FI sur toute la trajectoire, hors matrice.',true):'')+differing+
 stats([['Δ net D − G',fmt(second.net-totals.net)],['Δ frais',fmt(second.fees-totals.fees)],['Δ exposition',fmt(second.exposure-totals.exposure)],['Δ repli',fmt(second.dd-totals.dd)]])+
 row(sel('value','Courbes',[['end_value','Valeur nette'],['exposure','Exposition'],['fees','Frais'],['drawdown','Repli'],['net','Variation du jour']],S.value))+curves),card('Faut-il renforcer ou conserver ?',matrix(page)))+
 grid(await chartAt(a,aa,left),await chartAt(b,bb,right))+
 card('Même état avant le choix',local(bb,S.alt?'':S.right))+
 card('Décisions différentes',ds.length?pagination(ds,dsTable):hint('Aucun écart.'))+
 (page==='main'?contrasts():'');
}
function contrasts(){
 let all=M.tables.contrasts;
 if(!all)return hint('Intervalles en attente.');
 const rows=all.filter(q=>q.sample==='all'&&q.block===56&&q.family==='primary');
 return card('Contrastes principaux · journées complètes',table(['Contraste','N','Jours divergents','Δ net / jour','Bas 95 %','Haut 95 %','p Holm','Verdict'],rows.map(q=>[q.contrast,q.days,q.divergent_days,fmt(q.effect,6),fmt(q.lo,4),fmt(q.hi,4),fmt(q.p_holm,4),q.conclusion]))+
 details('Témoins, blocs et exclusions',records(all,'contrast coefficients sample block days effect lo hi p_holm conclusion'))+proof(M.paths.contrasts));
}
function local(d,policy=S.policy){
 if(!d||!policy)return hint('Pas de branche locale pour cette sélection.');
 const cases=tabName('divergences').filter(x=>x.policy===policy);
 const z=cases.filter(x=>x.t===d.t);
 const ab=tabName('ablations').filter(x=>x.policy===policy);
 const remove=ab.find(x=>x.t===d.t);
 const first=key=>cases.find(x=>x.kind===key&&x.t>=S.t)?.t||cases.find(x=>x.kind===key)?.t;
 const controls=row(...[['add','Prochain ajout examiné'],['alert','Prochaine correction'],['trend','Prochaine rupture']].filter(([k])=>first(k)).map(([k,l])=>btn(l,'selectTime',first(k))));
 return `<p>État ${policy} · ${utc(d.t)} · ${d.side?'panier '+d.basket_id:'aucun panier à clôturer'}. ${why(d.reason)}.</p>`+controls+
 (z.length?hint('Interventions locales sur le même état pendant sept jours. Le modèle reprend la main ensuite. Ne pas additionner ces trajectoires.')+
 table(['Branche','Choix','Motif','Exécution','Frais','Qté × min','Net','Repli','Réexamen','Attente min','Tronqué'],z.map(x=>[x.branch,eventName(x),why(x.reason),utc(x.fill_time),fmt(x.fees),fmt(x.qty_minutes),cash(x.net),fmt(x.drawdown),x.reanalysis_action,fmt(x.delay_minutes),x.censored?'oui':'non']),i=>act('fork',z[i].state_id+'|'+z[i].branch)):hint('Sans occasion à copier à cet instant. Rejoindre une alerte ou un ajout examiné.'))+
 (remove?row(btn('Désactiver l’ajout L'+remove.line_id,'omit',policy+'|'+d.t,'go')):'')+
 (ab.length?details('Tester le retrait de chaque ajout · '+ab.length,table(['Ligne','Quand','Prix','Frais','P','Effet fixe','Effet rejoué'],ab.map(x=>[x.line_id,utc(x.t),fmt(x.entry_price),fmt(x.fees),pct(x.p),cash(x.effect_fixed),cash(x.effect_replay)]),i=>act('omit',policy+'|'+ab[i].t))):hint('Aucun ajout exécuté à retirer sur cette trajectoire.'));
}
function omission(x){
 return hint('Exploration. Retrait de la seule ligne L'+x.line_id+' de '+x.policy+' à '+utc(x.t)+' UTC. Nettoyage du débit de '+fmt(x.fees)+' et de son exposition de '+fmt(x.qty)+'.',true)+
 stats([['Avec ajout',fmt(x.with_net)],['Sans, sorties fixes',fmt(x.without_fixed)],['Sans, règles rejouées',fmt(x.without_replay)],['Effet ultérieur',fmt(x.following_effect)]])+
 graph([{name:'Valeur terminale',c:ink,pts:[[0,x.with_net,'point','Avec'],[1,x.without_fixed,'point','Sans, sorties fixes'],[2,x.without_replay,'point','Sans, rejoué']]}],{dots:true,title:'Avec et sans ajout',xname:'0 avec · 1 fixe · 2 rejoué'})+pre(x)
}
async function videoFacts(id){
 const selected=M.tables.marks.find(x=>x.id===id);
 const tags=id.startsWith('BC')?['BC1','BC2']:id.startsWith('CD')||id==='D1'?['CD1','CD2','D1']:[id];
 const cases=M.tables.marks.filter(x=>tags.includes(x.id));
 const to=cases.at(-1).closed;
 const tt=[...new Set(cases.flatMap(z=>[z.pointed,z.closed]))];
 const rows=[],orders=[],links=[];
 for(let p of ids){
  const book=await journal('pilot',p);
  for(let x of book.decisions.filter(x=>tt.includes(x.t))){
   let o=book.orders.find(v=>v.order_id===x.order_id);
   rows.push([p,x.t,x.side?'P'+x.basket_id+' '+sign(x.side):'aucun panier',pct(x.p_up),pct(x.p_down),fmt(x.risk),eventName(x),why(x.reason),utc(o?.fill_time),fmt(o?.fees)]);
  }
  for(let x of book.orders.filter(x=>x.t>=tt[0]-14400&&x.t<=to+86400))orders.push(x);
  let ix=book.transitions.find(x=>x.decision_time>=tt[0]-14400&&x.decision_time<=to+86400&&x.event==='special');
  if(ix&&p===S.policy)links.push(paired(ix,book));
 }
 const manual=M.tables.manual?.filter(x=>tags.includes(x.id))||[];
 const imposed=M.tables.imposed?.filter(x=>tags.includes(x.id))||[];
 const measures=M.tables.rulers.filter(x=>selected.cas.includes(x.cas));
 return card('Les trois vidéos · '+id,shortcutButtons()+hint('Politiques réellement simulées, sans remise à zéro aux jonctions. Un état à plat ne donne aucun panier à clôturer. Le seuil de nouvelle entrée est strictement supérieur à 33 %.')+
 table(['Politique','UTC','Avant','P hausse','P baisse','Risque projeté','Choix','Raison','Exécution','Frais'],rows.map(([p,t,...r])=>[p,utc(t),...r]),i=>act('pointPolicy',rows[i][0]+'|'+rows[i][1]))+
 details('Ordres simulés autour des repères',table(['Politique','Ordre','Demande','Exécution','Côté','Action','Quantité','Prix','Frais','Cause'],orders.map(o=>[o.policy,o.order_id,utc(o.t),utc(o.fill_time),sign(o.side),eventName(o),fmt(o.qty),fmt(o.price),fmt(o.fees),why(o.reason)]),i=>act('pointPolicy',orders[i].policy+'|'+orders[i].t)))+
 details('Règle historique · distincte du résultat',table(['Cas','Intervalles','Complets','Départ','Fin','Amplitude pointée','Bas local','Haut local'],measures.map(x=>[x.cas,x.intervals,x.complete,fmt(x.cursor_start),fmt(x.cursor_end),fmt(x.cursor_signed),fmt(x.local_low),fmt(x.local_high)])))+
 hint('Étude manuelle à positions imposées. Ces chiffres sont exclus de la performance des politiques.',true)+
 (imposed.length?'<h3>Choix à état imposé identique · sept jours</h3>'+table(['État','Branche','P','Seuil','Risque','Action','Exécution','Réexamen','Sens suivant','Frais','Net','Repli'],imposed.map(x=>[x.state_id,x.branch,pct(x.p),pct(x.threshold),fmt(x.risk),eventName(x),utc(x.fill_time),x.reanalysis_action,sign(x.next_side),fmt(x.fees),cash(x.net),fmt(x.drawdown)]),i=>act('imposed',M.tables.imposed.indexOf(imposed[i])))+proof(M.paths.imposed):'')+
 '<h3>Autres hypothèses de date et de durée</h3>'+
 table(['Repère','Essai','Entrée','Sortie','Quantité','Choc','Frais','Net','Repli','Durée min','Contexte'],manual.map(x=>[x.id,x.branch,utc(x.fill_time),utc(x.exit_time),fmt(x.qty),fmt(x.risk),fmt(x.fees),cash(x.net),fmt(x.drawdown),x.duration,x.comment]),i=>act('manual',M.tables.manual.indexOf(manual[i])))+
 (links.join('')||hint('Aucune réanalyse spéciale proche pour cette politique. Ouvrir Transitions pour les autres décisions.')));
}
const shortcutButtons=()=>row(btn('24 janvier · ajout','case','B6'),btn('27 janvier · alerte','case','BC1'),btn('29 janvier au 4 février','case','CD1'));

