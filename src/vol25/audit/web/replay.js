const nodes=['Données','Bougies','Variables','Motifs','Modèles','Décision','Exécution','Sortie','Évaluation'];
const why={hold:'Maintenir jusqu’à la limite ou au stop.',target:'Liquider au-delà de 16 000 bruts, limite intrabar 16 000,01.',target_high:'Objectif prioritaire si double contact.',trailing:'Plancher au meilleur brut des minutes précédentes moins 8 000.',reverse:'Sortie sur mouvement adverse et score opposé supérieur de plus de 0,1.',policy:'Réévaluation tous les 120 pas par continuation estimée.',transition:'Sortie sur commande du modèle de transition.',dqn:'Commande DQN conditionnée par la position.',ppo:'Commande PPO conditionnée par la position.',time24:'Limite archivée de 1 441 M1 avec stop.',abstain:'Aucune ouverture.'};
function policy(n=S.name){return n==='portfolio_selected'?F.selected:n.startsWith('fixed_')||n.startsWith('portfolio_')?n.slice(n.indexOf('_')+1):'hold'}
const stateName=x=>({'-1':'Censuré',0:'Expiration',1:'Cible stricte',2:'Invalidation',3:'Double contact'})[x]||na;
function context(){
 const i=S.i,t=stamp(i),g=F.start+i,d=signal(i),hist=book().filter(x=>x.decision<=i),last=hist.at(-1);
 const old=hist.findLast(x=>x.decision<i&&x.b>=i),active=last&&last.fill_time<=t&&last.exit_time>t?last:null;
 const entered=last&&last.fill_time<=t&&last.decision>=S.focus?last:active;
 const stale=d&&S.name.startsWith('entry_')?M.review.stale.find(x=>fold(x)&&x.name===S.name&&x.i===i):null;
 const blocked=old||stale;
 return {t,i,g,d,old,active,entered,blocked,stale,decision:hist.find(x=>x.decision===i),focus:focusTrade()}
}
function replayBar(c){
 const {t,i}=c;
 return `<div class="row"><span class="eyebrow">${esc(S.name)} · ${F.key} · M1 n° ${c.g}</span><i></i>${btn('← Retour à la sélection','back')}${btn(S.blind?'Révéler le futur':'Masquer le futur','reveal','','go')}</div>
 <div class="row"><h1>${utc(t)} UTC</h1><span class="tag">${S.blind?'◉ Futur masqué':'◇ Lecture rétrospective'}</span>${S.rev&&S.blind?'<small>Futur déjà consulté</small>':''}</div>
 <div class="menu">${btn('↤ Début','start')}${btn('←','step',-1)}${btn(timer?'Ⅱ Pause':'▶ Lecture','play','','active')}${btn('→','step',1)}${sel('step','Pas (min)',[1,5,15,60,240,1440],S.step)}${sel('speed','Pas/s',[1,2,4,8],S.speed)}${btn('Décision','jump')}${btn('Zoom +','zoom',.65)}${btn('Zoom −','zoom',1.55)}<input id="time" type="datetime-local" value="${utc(t).replace(' ','T')}" aria-label="Clôture UTC" max="${utc(stamp(S.blind?S.focus:F.n-1)).replace(' ','T')}">${btn('Fixer ce cas','pin')}</div>
 <div class="row">${sel('tf','Vue principale',units,S.tf)}${sel('sub','Détail',units,S.sub)}${['M1','M5','M15','H1','H4'].map(k=>btn(k,'quick',k,S.sub===k?'active':'')).join('')}<i></i><small>← → · espace · D · ${S.zoom} bougies</small></div>`
}
function mapRow(){
 const rule=S.name.startsWith('rule_')||S.name==='abstain',used=selectedMembers().some(k=>k.includes('neighbors')||['knn','kit_pair'].includes(k));
 return `<div class="eyebrow">Archive d’apprentissage → prédiction ultérieure → portefeuille → bilan</div><div class="menu path">`+
 nodes.map((name,j)=>{const off=(j===3&&!used)||(rule&&[2,4].includes(j))||(S.blind&&j===8);
 return btn((j+1)+' '+name+(off?' ◌':''),'node',j,(j===S.node?'active ': '')+(off?'off':''))}).join(' → ')+
 '</div><small>◌ Branche de comparaison ou masquée. Les poids sont gelés. Les colonnes de résultats restent séparées de la décision.</small>'
}
function story(c,r){
 const {t,i,g,d,old,active}=c,prior=signal(i-1),v=B[g*5+4],move=i>0?(v-B[g*5-1])/100:null;
 let reason=c.stale?'Confirmation refusée. Le déclencheur de '+utc(c.stale.trigger_time)+' est survenu pendant la position '+c.stale.prior_id+'.':old?'La position précédente bloque une nouvelle entrée sur cette minute.':d?'Signal admis en attente de cotation.':'Aucune instruction d’entrée.';
 if(S.name.startsWith('fixed_')&&!old)reason='Entrées imposées par le portefeuille de référence. '+(d?'Ancre présente.':'Pas d’ancre.');
 if(S.name==='abstain'||S.name==='portfolio_selected'&&F.selected==='abstain')reason='Abstention systématique.';
 let known=active?sign(active.side)+' depuis '+utc(active.fill_time)+' à '+fmt(active.entry_price):'Sans position en cours';
 let change=prior===d?'Signal inchangé.':sign(prior)+' → '+sign(d);
 if(r.previous)for(let j=0;j<2;j++){
 const cur=r.p[j]>r.th[j],past=r.previous.p[j]>r.th[j];
 if(cur!==past)change+=' '+(j?'Hausse':'Baisse')+' '+(cur?'au-dessus du seuil':'sous le seuil ou à égalité')+' ('+fmt(r.previous.p[j],7)+' → '+fmt(r.p[j],7)+').'
 }
 const rule=S.name.startsWith('rule_');
 if(policy()==='abstain'||S.name==='abstain')r.reason='';
 if(S.name.startsWith('portfolio_')&&['ppo','dqn'].includes(policy()))reason+=(t%14400?' Hors clôture H4, aucune nouvelle commande.':' Commande sur clôture H4.');
 if(c.stale)r.reason+=' Origine indisponible pour le portefeuille.';
 return `<div class="eyebrow">Signal · ${sign(d)}</div><h2>Que savait le modèle ?</h2><p>Clôture M1 à <b>${fmt(v/100)}</b>. ${known}. ${rule?'Règle déterministe sur les prix.':r.summary}</p>
 <h3>Qu’est-ce qui change ?</h3><p>${i>0?'Variation de '+fmt(move)+' depuis la dernière M1. '+change:'Première décision du pli.'} ${i>0&&stamp(i-1)+60!==t?'Lacune avant cette clôture.':''}</p>
 <h3>Pourquoi cette action ?</h3><p>${reason} ${rule?'Voir le détail de la règle.':r.reason}</p>
 <h3>Prochaine condition</h3><p>${active?why[policy()]+' Invalidation à '+fmt(active.entry_price-active.side*8000)+'.':d&&!c.blocked?'Ouverture à '+utc(t+60)+' si la grille est continue. Prix encore inconnu.':rule?'Attendre une configuration complète.':'Attendre un signal actif et une position libre.'}</p>
 <small>Latence 1 min · 100 aller-retour · limite ${policy()==='time24'?'1 441 minutes':'14 jours'} · pas de ticks S1.</small>`
}
function tradeDetail(x){
 if(!x)return hint('Aucune transaction à cette décision. Une alerte peut être bloquée ou ne pas avoir de cotation admissible.');
 const trail=policy(x.name)==='trailing';
 return `<div class="eyebrow">${x.id} · ${x.name} · ${sign(x.side)}</div>${stats([['Gain brut',cash(x.gross)],['Coût',fmt(x.gross-x.net)],['Gain net',cash(x.net)],['Sortie',x.reason]])}`+
 table(['Étape','UTC','Prix / observation'],[
 ['Origine',utc(x.trigger_time),'signal'],['Décision',utc(x.decision_time),'latence '+x.delay_minutes+' min depuis origine'],['Ouverture',utc(x.fill_time),fmt(x.entry_price)],
 ['Objectif strict',utc(x.first_target),fmt(x.entry_price+x.side*16000)+' exclu'],['Premier marché > seuil',utc(x.first_market_time),'observation brute'],['Première exécution > seuil',utc(x.first_exec_time),'selon grille'],
 ['Invalidation fixe',x.reason==='stop'?utc(x.exit_time):'—',fmt(x.entry_price-x.side*8000)],['Ordre de sortie',utc(x.exit_decision_time),why[policy(x.name)]],['Liquidation',utc(x.exit_time),fmt(x.exit_price)],['Échéance théorique',utc(x.fill_time+(policy(x.name)==='time24'?1441:20160)*60),'sous réserve de continuité']])+
 (x.ambiguous?hint('Ordre inconnu. Scénario bas, stop d’abord. Scénario haut, franchissement d’abord. Aucun chemin intraminute déduit.',true):'')+
 stats([['Favorable (MFE)',fmt(x.mfe)],['Adverse (MAE)',fmt(x.mae)],['Recul maximal',fmt(x.drawdown)],['Rendu sur le brut',fmt(x.given_back)],['Meilleur net exécutable',fmt(x.best_exec_net)],['Net potentiel après sortie',fmt(x.post_best_net)]])+
 `<p>Meilleure exécution observée à ${utc(x.best_exec_time)}. Après liquidation, sommet descriptif à ${utc(x.post_peak_time)}, suivi arrêté à ${utc(x.post_end)} (${x.post_reason||'—'}). Ces extrêmes ne sont pas des prix garantis. ${trail?'Plancher mobile actualisé à la minute suivante.':''}</p>`+details('Ligne enrichie complète',pre(x))
}
async function replay(){
 const c=context(),{i,t,g,focus}=c;
 const [a,b,r]=await Promise.all([bar(S.tf),bar(S.sub),ratings(i)]);
 if(i>0&&F.th[S.name])r.previous=await ratings(i-1);
 let marks=[],lvl=[],x=S.blind?c.active:focus||c.active;
 if(c.d&&S.name.startsWith('entry_')){
 const delta=await get('origin-'+S.key+'-'+S.name,Int16Array);
 c.trigger=stamp(i-delta[i])
 }
 if(c.d&&S.name.startsWith('shift_'))c.trigger=t-86400*parseInt(S.name.slice(6));
 if(c.trigger){marks.push([c.trigger,'A',ink]);r.reason+=' Origine du consensus à '+utc(c.trigger)+' UTC.'}
 if(i>=S.focus)marks.push([stamp(S.focus),'D',gold]);
 if(x){
  if(!S.blind)marks=tradeMarks(x);
  else marks.push([x.fill_time,'E',ink]);
  if(!S.blind||x.fill_time<=t)lvl=levels(x);
  if(policy()==='trailing'&&t>x.fill_time){
   let peak=0;for(let j=F.start+x.a;j<Math.min(g+1,F.start+x.b);j++)peak=Math.max(peak,x.side*(B[j*5+(x.side>0?2:3)]/100-x.entry_price));
   lvl.push([x.entry_price+x.side*(peak-8000),'↗ suivi',gold,'5 2'])
  }
 }
 const left=card('',candles(a,S.tf,t,S.zoom,marks,lvl)+`<div class="legend"><span class="good">□ hausse</span><span class="bad">■ baisse</span>┆ trou · A origine · D alerte · E entrée · ◆ cible · × sortie</div><div class="line"></div>`+candles(b,S.sub,t,S.zoom,marks,lvl));
 return replayBar(c)+`<div class="split" style="margin-top:12px"><div>${left}</div><aside>${card('',story(c,r))}</aside></div>`+
 (!S.blind?card('Cas d’origine · futur révélé',tradeDetail(focus)+row(focus?.base_id?btn('Comparer les sorties','comparison'):btn('Comparer le consensus','comparison'),focus?btn('Aller à la liquidation','exit'):'',btn('Étiquette de la minute visible','node',8))):'')+
 card('',mapRow())+`<div id="details">${await nodeBody(c,r)}</div>`
}
function stop(){clearInterval(timer);timer=null}
function move(t){
 let i=clamp(upper(B,t)-F.start,0,S.blind?S.focus:F.n-1);
 if(t>stamp(S.i)&&i===S.i)i=Math.min(i+1,S.blind?S.focus:F.n-1);
 S.i=i;if(i===(S.blind?S.focus:F.n-1))stop()
}
function play(){
 if(timer){stop();return render()}
 if(S.i===(S.blind?S.focus:F.n-1))S.i=Math.max(0,S.focus-20*S.step);
 timer=setInterval(()=>{if(!$('work').textContent){move(stamp(S.i)+S.step*60);render()}},1000/S.speed);
 return render()
}
