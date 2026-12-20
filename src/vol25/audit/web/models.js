function selectedMembers(n=S.name){
 if(F.raw.includes(n))return [n];
 if(n==='with_neighbors')return [...F.members,...F.neighbors];
 if(n.startsWith('rule_')||n==='abstain'||n==='portfolio_selected'&&F.selected==='abstain')return [];
 return F.members
}
function decide(p,th){
 const a=p[0]>th[0],b=p[1]>th[1];
 return a&&b?Math.sign(p[1]-p[0]):+b-+a
}
function transform(v,m,k){
 const a=F.cal[m]?.[['down','up'][k]],x=clamp(v,1e-6,1-1e-6);
 return a?.slope!=null?1/(1+Math.exp(-(a.intercept+a.slope*Math.log(x/(1-x))))):v
}
async function ratings(i){
 const z=await get('raw-'+S.key+'-'+chunk(i),Float64Array),j=i%4096*2*F.raw.length;
 let raw={},cal={};
 F.raw.forEach((m,l)=>{raw[m]=[0,1].map(k=>clamp(z[j+l*2+k],0,1));cal[m]=raw[m].map((x,k)=>transform(x,m,k))});
 const members=selectedMembers(),method=F.th[S.name]?S.name:'consensus',th=F.th[method],scores=method==='uncalibrated'?raw:cal;
 const mean=keys=>[0,1].map(k=>((method==='uncalibrated')?[...keys].sort((a,b)=>F.sources[a].split('/')[3]==='tab' && F.sources[b].split('/')[3]!=='tab'?-1:F.sources[b].split('/')[3]==='tab' && F.sources[a].split('/')[3]!=='tab'?1:a<b?-1:1):keys).reduce((a,m)=>a+scores[m][k],0)/keys.length);
 const p=mean(members.length?members:F.members),d=decide(p,th);
 const summary=members.length?`${method==='consensus'&&S.name!==method?'Référence au même instant. ':''}Scores ↓ ${fmt(p[0],6)} et ↑ ${fmt(p[1],6)}.`:'';
 let reason=members.length?`↓ ${p[0]>th[0]?'>':'≤'} ${fmt(th[0],8)} et ↑ ${p[1]>th[1]?'>':'≤'} ${fmt(th[1],8)}. ${p[0]>th[0]&&p[1]>th[1]?'Les deux passent, le plus grand gagne.':''}`:'';
 if(!F.th[S.name]&&members.length)reason+=' Le signal final suit la variante '+S.name+'.';
 return {raw,cal,members,method,th,scores,mean,p,d,summary,reason}
}
async function features(i){
 let n=M.layout.features.length,j=i%4096*n;
 const z=await get('features-'+F.year+'-'+chunk(i),Float32Array);
 return Object.fromEntries(M.layout.features.map((k,l)=>[k,z[j+l]]))
}
async function aux(i,dir=side(S.way)){
 let z=await get('aux-'+S.key+'-'+dir+'-'+chunk(i),Float32Array);
 const a=i%4096*139;return z.slice(a,a+139)
}
function evidence(r,c){
 if(!r.members.length){
 const g=c.g,rows=Array.from({length:21},(_,j)=>Array.from(B.slice((g-20+j)*5,(g-20+j)*5+5))),before=rows.slice(0,-1);
 const high=Math.max(...before.map(x=>x[2]))/100,low=Math.min(...before.map(x=>x[3]))/100,avg=before.reduce((a,x)=>a+x[2]-x[3],0)/2000;
 return card('Signal déterministe · '+S.name,`<p>${sign(c.d)}. Aucun score de consensus requis. La cassure compare la clôture aux vingt extrêmes précédents, après vingt minutes sans lacune.</p>`+stats([['Plus haut 20',fmt(high)],['Plus bas 20',fmt(low)],['Largeur moyenne',fmt(avg)],['Clôture',fmt(rows[20][4]/100)]])+table(['UTC','O','H','B','C'],rows.map(([t,...xs])=>[utc(t),...xs.map(x=>fmt(x/100))]))+code('rules','RuleConfig')+code('rules','signals')+proof(F.base+'/signals.parquet'))
 }
 const {members,th,p,method,scores}=r;
 const scored=F.th[S.name]!=null;
 const rem=members.filter(k=>k!==S.remove),delta=r.mean(rem);
 return card((scored?'Décision':'Référence simultanée')+' · '+method,
 hint(`${r.summary} ${r.reason} En cas d’égalité active, rester neutre. Lecture officielle de ${S.name} · <b>${sign(c.d)}</b>. ${scored?(r.d===c.d?'Recomposition conforme.':'Différence numérique, signal gelé conservé.'):'La variante peut décaler, filtrer ou remplacer cette référence.'}`)+
 table(['Sens','Somme / n','Score recalculé','Seuil strict','Marge'],['↓ Vente','↑ Achat'].map((l,k)=>[l,members.reduce((a,m)=>a+scores[m][k],0)+' / '+members.length,p[k],th[k],p[k]-th[k]]))+
 table(['Contributions ↗','Brut ↓','Brut ↑','Transformé ↓','Transformé ↑','Part ↓','Part ↑'],members.map(m=>[m,...r.raw[m],...r.cal[m],...scores[m].map(v=>v/members.length)]),j=>act('model',members[j]))+
 (members.length>1?row(sel('remove','Essai local sans un membre',[['','Aucune suppression'],...members],S.remove),S.remove&&rem.length<members.length?`Moyenne des ${rem.length} autres · ↓ ${fmt(delta[0],9)} ↑ ${fmt(delta[1],9)} · ${sign(decide(delta,th))}. Seuils inchangés. Ni réajustement ni simulation de portefeuille.`:''):'')+
 '<p>Transformation par sens. Borne du score brut entre 10⁻⁶ et 1 − 10⁻⁶, puis sigmoïde de l’interception plus la pente multipliée par le logit. Exception pour la fréquence, la moyenne brute et les replis documentés.</p>'+
 proof(F.base+'/thresholds.json')+proof(F.base+'/calibration.json')+code('scoring','decide')+code('scoring','calibrate')+code('scoring','worker'))
}
function way(){return sel('way','Sens examiné',[[-1,'Vente'],[1,'Achat']],S.way)}
function modelsInfo(c,r){
 const m=S.model,k=m.replace('_neighbors',''),neural=!!F.hist[k],w=F.sources[m],weight=neural?w.replace(m+'.npy',k+'/weights.pt'):w.includes('/tab/')?w.replace(m+'.npy','extras/'+side(S.way)+'/models.joblib'):w.replace(m+'.npy','weights/'+m+'-'+(S.way>0?1:0)+'.joblib');
 const shape=m==='partial'?482:m==='short_context'?126:m==='without_order'?357:['knn','kit_pair'].includes(m)?10:['hazard','logit_weekly','logit_monthly','logit_frozen'].includes(m)?42:m==='frequency'?0:362;
 const items=F.raw.map(n=>[n,r.members.includes(n)?'● Oui':'—',F.members.includes(n)?'◆ Oui':'—',F.dtypes[n],...r.raw[n],...r.cal[n],sign(signal(S.i,n))]);
 let anchor=c.g;while(anchor>0&&rawTime(anchor)%900&&rawTime(anchor-1)===rawTime(anchor)-60)anchor--;
 const updates=F.updates[side(S.way)]||[];
 return card('Scores des 31 producteurs',row(sel('model','Modèle',F.raw,m),way())+
 `<p><b>${m}</b> · ${neural?'Tenseur par exemple 32 × 5 × 7. Branches M1, M5, M15, H1 et H4. Dernier calcul neuronal à '+utc(rawTime(anchor))+' puis réutilisation jusqu’au prochain quart d’heure ou trou.':w.includes('witness')?'Témoin 32 × 5 × 7, soit 1 120 entrées.':'Entrées tabulaires par exemple · '+shape+' valeurs. Les colonnes dépendent de la référence.'} Sortie ↓ / ↑, deux valeurs par instant. Les contributions indiquent les entrées de la formule, sans interprétation causale.</p>`+
 stats([['Brut ↓',fmt(r.raw[m][0],9)],['Brut ↑',fmt(r.raw[m][1],9)],['Score ↓',fmt(r.cal[m][0],9)],['Score ↑',fmt(r.cal[m][1],9)]])+
 details('Paramètres et apprentissage antérieur',pre({calibration:F.cal[m],seuil:F.th[m],train:F.split.train,validation:F.split.valid,cal:F.split.cal,tune:F.split.tune,historique:F.hist[k],effectif:F.tabinfo[side(S.way)].training_rows})+(m.includes('weekly')||m.includes('monthly')?records(updates.filter(x=>Object.values(x).filter(v=>v>1e9&&v<2e9).every(v=>v<=c.t))):''))+
 proof(w,'Score brut archivé')+proof(weight,'Poids ou paramètres de la branche')+
 (neural?code('neural','compress')+code('neural','build_model')+code('neural','_prob'):w.includes('witness')?code('reference','representation'):code('tab','columns')+code('tab','side_run'))+
 table(['Modèle ↗','Dans le calcul','Dans consensus','Précision','Brut ↓','Brut ↑','Score ↓','Score ↑','Signal seul'],items,j=>act('model',F.raw[j]))+
 hint('DQN et PPO sont des politiques distinctes, utilisées seulement dans leurs variantes. Les voisins du siamois et sa sortie directe sont distincts. Aucune commande IRL sur ce parcours. Les annotations humaines du carnet sont exclues.'))
}
async function nearest(c){
 const s=side(S.way),offset=s==='down'?0:1,method=S.metric;
 const [lab,extra,z]=await Promise.all([labels(s),aux(c.i),get('bank-'+S.key+'-'+(F.metrics.includes(method)?method:'siamese'),Float32Array)]);
 const j=upper(z,c.g,30)*30;
 const bank=Array.from({length:7},(_,l)=>[z[j+2+offset*7+l],z[j+16+offset*7+l]]);
 const tab=m=>Array.from({length:12},(_,l)=>[extra[m+l],extra[m+12+l]]);
 let group=method==='knn'?tab(0):method==='kit_pair'?tab(24):bank;
 group=group.filter(([id,d])=>id>=0&&Number.isFinite(d));
 if(!group.length)return hint(na);
 const v=group[S.neighbor%group.length][0],q=F.metrics.includes(method)?z[j]:c.g;
 const ep=id=>lab[id*7+2];
 const compareRows=(xs,m)=>table([m+' ↗','Décision UTC','Distance','Épisode positif','Issue passée'],xs.filter(([id])=>id>=0).map(([id,d])=>[id,utc(rawTime(id)),fmt(d,7),S.show&&ep(id)>0?ep(id):'—',S.show?stateName(lab[id*7]):'masquée']),l=>act('neighbor',m+'|'+l));
 return card('Voisins historiques',row(way(),sel('metric','Distance',['knn','kit_pair',...F.metrics],method),btn(S.show?'Masquer les suites':'Révéler les suites historiques','future'))+
 `<p>Décision courante n° ${c.g}. Requête n° ${q} à ${utc(rawTime(q))}. Les distances euclidiennes dans deux représentations différentes ne sont pas sur la même échelle. Les banques proviennent du passé d’apprentissage. La banque neuronale écarte les doublons de groupe. Les exemples ne prouvent pas une cause.</p>`+
 grid('<h3>Candidat · '+q+'</h3>'+priceStrip(q,S.show&&!S.blind),'<h3>Référence · '+v+'</h3>'+priceStrip(v,S.show))+
 (S.blind?hint('Le préfixe du candidat reste coupé à la requête en mode aveugle.'):'')+
 (S.show?`<p>${new Set(group.map(x=>ep(x[0])).filter(v=>v>0)).size} épisodes positifs distincts dans cette sélection. Un échec sans identifiant de succès reste hors de ce décompte.</p>`:'')+
 grid(compareRows(tab(0),'knn'),compareRows(bank,F.metrics.includes(method)?method:'siamese'))+compareRows(tab(24),'kit_pair')+
 proof(R+'neural/'+S.key.replace('-','/')+'/'+(F.metrics.includes(method)?method:'siamese')+'/neighbors.npz')+proof(R+'tab/'+S.key.replace('-','/')+'/extras/'+s+'/knn_indices.npy')+code('neural','bank')+code('tab_risk','neighbor'))
}
async function riskModel(c,r){
 const z=await aux(c.i),h=[240,720,1440,4320,10080,20160,40320],m=S.hazard||'hazard',a=48+21*['hazard','knn','kit_pair'].indexOf(m);
 const count=F.tabinfo[side(S.way)].risk_counts;
 const xs=h.map((v,j)=>[v,...z.slice(a+j*3,a+3+j*3)]);
 const evidence=S.blind?[]:M.review.support.filter(z=>fold(z)&&z.method===m&&z.side===side(S.way));
 const prior=r.raw.frequency[S.way>0?1:0];
 return card('Risques concurrents · '+side(S.way),row(way(),sel('hazard','Estimateur',['hazard','knn','kit_pair'],m))+
 (!Number.isFinite(xs[5][1])?hint('À 14 jours, la banque n’a plus de suivi suffisant. V2 remplace le score brut par la fréquence d’apprentissage de '+fmt(prior,9)+'. Aucune incidence n’est imputée sur la courbe.',true):'')+
 (S.blind?'':details('Disponibilité sur tout le test',records(evidence,'horizon n supported missing fallback_14d')))+
 graph(['Cible','Invalidation','Sans contact'].map((name,k)=>({name,c:[mint,red,ink][k],d:['','5 3','2 3'][k],pts:xs.map(r=>[r[0],r[k+1],'horizon',r[0]])})),{hi:1,xname:'minutes'})+
 table(['Horizon min','Cible','Adverse','Non résolu','Effectif à risque / voisins'],xs.map(([h,...p],j)=>[h,...p.map(v=>pct(v)),m==='hazard'?count?.[j]:12]),j=>act('horizon',h[j]))+
 '<p>Incidences estimées archivées, sans intervalle individuel disponible. Les voisins utilisent douze références. Les bornes par cohorte sont accessibles après révélation.</p>'+
 details('Quantiles estimés et ablations V2',table(['Variable','10 %','50 %','90 %'],[['Potentiel',...z.slice(132,135)],['Durée',...z.slice(135,138)],['Recul','—',z[138],'—']])+
 '<p>Chaque ligne enlève une branche du modèle tabulaire et réutilise les variantes réajustées en V2. Le résultat ne mesure pas une cause.</p>'+
 table(['Branche retirée','Score de la variante','Variation Brier test'],units.map((u,j)=>[u,z[111+j],S.blind?'masquée':F.ablate.find(x=>x.name==='no_'+u&&x.side===side(S.way))?.delta_vs_all])))+
 proof(R+'tab/'+S.key.replace('-','/')+'/extras/'+side(S.way)+'/'+m+'_incidence.npy')+code('tab_risk','competing')+code('tab_risk','aj_neighbors')+code('tab','side_run'))
}
async function outcome(g,d){
 const l=await labels(d),[status,n,episode,hit,loss,observed,priority]=l.slice(g*7,g*7+7),t=rawTime(g);
 const limit=Date.UTC(new Date(t*1000).getUTCFullYear()+1,0,1)/1000;
 const history=await get('edge-'+F.year+'-'+d,Int32Array),base=(g-F.start)*3;
 const actual=history[base+1],duration=history[base],ep=history[base+2],ok=duration>0;
 return {sens:d,issue:ok?stateName(actual):'Censuré / indisponible',minutes:ok?duration:null,episode:ok&&ep>0?ep:null,cible_min:ok&&hit>0&&hit<=duration?hit:null,stop_min:ok&&loss>0&&loss<=duration?loss:null,observé:Math.max(0,Math.min(observed,(limit-t)/60-1)),priorité:ok?priority:null}
}
async function nodeBody(c,r){
 const {i,t,g,old,active,d,focus}=c,p=policy(),s=side(S.way);
 switch(S.node){
 case 0:return card('M1 · source et disponibilité',stats([['Ouverture UTC',utc(t-60)],['Clôture UTC',utc(t)],['Attente depuis la précédente',fmt((t-rawTime(g-1))/60)+' min']])+table(['Ouverture','Haut','Bas','Clôture'],[Array.from(B.slice(g*5+1,g*5+5),x=>fmt(x/100))])+
 '<p>Le Parquet est horodaté à l’ouverture. Les données connues à la décision finissent à la clôture indiquée. Prix commun assimilé au milieu, Bid et Ask inconnus. Aucune interpolation.</p>'+proof(M.feed.paths[0],'Origine consignée par V2. La lecture locale utilise uniquement l’archive admissible.')+proof(R+'bars.parquet')+code('native','_validate')+code('native','_roll'))
 case 1:{
 const f=await features(i),rows=await Promise.all(units.map(async u=>{
 const b=await bar(u),end=upper(b,t),n=M.layout.lengths[u];let count=0,last=0;
 for(let j=Math.max(0,end-n+1);j<=end;j++)if(b[j*5+1]&&(u!=="M1"||b[j*5]>t-n*60)){count++;last=b[j*5]}
 return [u,count,n,utc(last),last?fmt((t-last)/60):'—',f[u+'_mask'],fmt(f[u+'_age'],6),pct(f['partial_'+u+'_fraction'])]
 }));
 return card('Bougies distinctes · profondeur native',table(['Unité ↗','Valides','Fenêtre','Dernière UTC','Âge min','Masque','Âge relatif','Partielle'],rows,k=>act('quick',units[k]))+'<p>Une branche incomplète a son masque propre. L’état en formation est fourni à la variante partial. Les cinq branches des réseaux utilisent les clôtures disponibles.</p>'+proof(R+'native/'+S.tf+'_ohlc.npy')+code('native','_align')+code('native','_encode'))}
 case 2:{
 const f=await features(i);
 return card('Descripteurs de la minute','<p>Corps et mèches divisés par la hauteur de la bougie. Rendement logarithmique × 1 000. Compression relative à la hauteur moyenne des vingt précédentes au maximum. Le préfixe partial_ désigne une période encore en formation.</p><input id="feature" type="search" placeholder="Filtrer, par exemple H4_body" aria-label="Variable"><div id="variables">'+table(['Variable','Valeur float32 relue'],Object.entries(f))+'</div>'+proof(R+'native/descriptors.npy')+proof(R+'native/partial.npy')+code('native','_patterns')+code('native','_roll'))}
 case 3:return nearest(c);
 case 4:return modelsInfo(c,r)+await riskModel(c,r);
 case 5:{
 let note='';
 for(const m of r.members.filter(k=>['knn','kit_pair'].includes(k))){
 for(const [j,side] of ['down','up'].entries()){
 const z=await aux(i,side);
 if(!Number.isFinite(z[(m==='knn'?69:90)+15]))note+=hint(m+' · '+side+' · incidence à 14 jours non disponible. Repli du score brut sur la fréquence d’apprentissage '+r.raw.frequency[j]+'.',true)
 }}
 return note+evidence(r,c)
 }
 case 6:{
 let x=c.decision;
 return card('Décision et exécution',table(['Étape','État'],[['Origine du signal',d?utc(c.trigger||t):'—'],['Signal à '+utc(t),sign(d)],['Position préalable',old?sign(old.side)+' · déclenchée à '+utc(old.decision_time):'Libre'],['Admissibilité',c.stale?'Origine occupée à '+utc(c.stale.trigger_time):old?'Bloquée':!d?'Sans signal':S.blind?'Cotation à vérifier':x?'Acceptée':M.review.rejections.find(z=>fold(z)&&z.i===i&&z.name===S.name)?.reason||'Refus'],['Ouverture possible',d&&!c.blocked?utc(t+60):'—'],['Exécution',S.blind?'En attente':x?utc(x.fill_time)+' · '+fmt(x.entry_price):'—']])+
 (S.name.startsWith('entry_')?code('portfolio_engine','confirm'):'')+(S.name.startsWith('shift')?code('portfolio','shifted'):'')+proof(F.port+'/trades.parquet')+code('portfolio_engine','ledger'))}
 case 7:{
 const rl=['dqn','ppo'].includes(p),z=rl||p==='transition'?(await get((rl?'rl-':'transition-')+S.key)).filter(x=>x.decision_time===t):[];
 return card('Politique · '+p,hint(why[p])+
 (active?`<p>Prix ${fmt(active.entry_price)} · cible au-delà de ${fmt(active.entry_price+active.side*16000)} · invalidation à ${fmt(active.entry_price-active.side*8000)}.</p>`:'')+
 (rl||p==='transition'?((z.length?records(z):hint('Aucune commande à cet instant.'))+proof(F.port+(rl?'/rl_actions.parquet':'/transition.parquet'))+code('portfolio_rl',rl?'actions':'transition')):'')+
 (p==='policy'?details('Coefficients de continuation',pre(F.policy))+proof(F.port+'/exit_policy.npz')+code('portfolio_engine','state'):'')+
 (S.name==='portfolio_selected'?pre(F.simple):'')+
 (S.blind?'Résultat masqué.':tradeDetail(focus))+code('portfolio_engine','leg')+code('portfolio_engine','net_cents'))}
 case 8:return S.blind?hint('Futur masqué. La révélation est volontaire.'):card('Étiquettes futures de la M1 visible',records(await Promise.all(['down','up'].map(d=>outcome(g,d))))+
 '<p>Le test retient les cas résolus avant la fin du pli. En cas de contacts simultanés sans priorité, possibilité cible d’abord ou invalidation d’abord. Comparaison à la fréquence de base sur le même pli.</p>'+
 records(M.perf.filter(x=>fold(x)&&[S.name,'frequency'].includes(x.method)),'method side resolved base alerts precision episodes episode_recall')+
 proof(R+'labels/'+s+'.parquet')+code('barriers','outcome')+code('analysis','window'))
 }
}
