'use strict';
const direction=d=>d.side_test||d.signal||0;
function evidence(d,prev){
 if(!d)return hint('Pas de décision à cet instant.');
 const v=direction(d),dir=v?sign(v):'Deux sens examinés',p=d.p;
 const rule=d.policy[0]==='N'?'Aucun ajout autorisé':d.policy[0]==='S'?'Ajouts avec filtre strict':'Ajouts sans nouveau seuil de potentiel';
 const attention=d.trend===-d.side&&d.side?'Rupture opposée':d.local===-d.side&&d.side?'Alerte locale':'Aucune rupture opposée';
 const state=d.side?`${attention}. ${rule}. ${d.suspended?'Ajouts suspendus.':''}`:'Aucun panier à clôturer. Une ouverture exige un signal réarmé et une probabilité strictement supérieure à 33 %.';
 const source=d.valid?`${d.motif} · ${d.regime}. Variations 1 h et 4 h de ${fmt(d.move60)} et ${fmt(d.move240)}.`:'Historique incomplet ou échelle indisponible.';
 const delta=prev?`Depuis ${utc(prev.t)} · cours ${fmt(d.price-prev.price)}, signal ${desc(prev.signal)} → ${desc(d.signal)}, exposition ${fmt(prev.exposure)} → ${fmt(d.exposure)}.`:`Signal ${sign(d.signal)}. Échelle passée ${fmt(d.scale)}.`;
 return `<small>${d.policy} · D${d.t} · ${d.event==='special'?'réanalyse':'H4'}</small><div class="delta">${eventName(d)}</div>`+
 stats([['P hausse > 16 000',pct(d.p_up)],['P baisse > 16 000',pct(d.p_down)]])+
 '<div class="why">'+[['Que sait le modèle ?',source],['Qu’est-ce qui change ?',delta],['Pourquoi cette action ?',why(d.reason)+'. '+dir+(v?' · '+pct(p)+' contre > 33 %.':'')],['Pourquoi renforcer ou sortir ?',state+' Risque avec 0,25 de plus · '+fmt(d.risk)+' / 8 000.']].map(([q,a],i)=>`<b>${i+1}</b><p><strong>${q}</strong><small>${a}</small></p>`).join('')+'</div>'+
 details('Filtres, support et incertitude',ruleView(d))+details('Observation exacte de la décision',pre(d))
}
function ruleView(d){
 const q=['up','down'];
 return hint('Franchir strictement 16 000 avant une excursion adverse ≥ 8 000 sous quatorze jours. Probabilité = (succès + 1) / (résolutions + 2). Minimum 80 observations et trois groupes de succès sur le passé purgé du pli.')+
 table(['Sens','P','Succès / résolutions','Groupes','Avantage unitaire','Effectif','Net P10 · P50 · P90'],q.map((k,i)=>[i?'Baisse':'Hausse',pct(d['p_'+k]),fmt(d['wins_'+k])+' / '+fmt(d['n_'+k]),fmt(d['events_'+k]),fmt(d['edge_'+k]),fmt(d['n_edge_'+k]),[10,50,90].map(z=>fmt(d['q'+z+'_'+k])).join(' · ')]))+
 `<p>Le net attendu de la tranche de 0,25 vaut ${fmt(d.edge==null?null:d.edge*.25)}. Les quantiles décrivent le proxy historique de résultat unitaire, toutes sorties de sa règle incluses.</p>`+
 table(['Règle','Valeur','Limite'],[['Variations de même signe',d.move60*d.move240>0?'oui':'non','1 h et 4 h'],['Amplitude sur 4 h',fmt(Math.abs(d.move240)),d.scale?'&gt; '+fmt(.35*d.scale):na],['Alerte sur 1 h',fmt(Math.abs(d.move60)),d.scale?'&gt; '+fmt(.30*d.scale):na],['Continuation',sign(d.continuation),'3 H4'],['Rupture',sign(d.trend),'12 H4'],['Reprise',sign(d.resume),'sens après repli'],['Confirmation',sign(d.lower),'15 min'],['Choc projeté',fmt(d.shock_projected),'8 000 × quantité'],['Exposition projetée',fmt(d.exposure_projected),'≤ 1'],['Perte du panier',fmt(Math.max(0,-d.basket_net)),'&lt; 8 000'],['Repli',fmt(d.drawdown),'&lt; 12 000'],['Âge en heures',fmt(d.age/60),'&lt; 1 008']]);
}
function provenance(key=S.scope,table='decisions'){
 let dir=key==='main'||key==='pilot'?key:key.length===1?'pilot/isolated/'+key:'variants/'+key;
 let file='artifacts/v3_vol25/'+dir+'/'+table+'.parquet';
 return proof(file)+proof('artifacts/v2_16000/research/bars.parquet')+code('engine','_decide')+code('engine','_ordinary')+code('engine','_special')+code('reference','observations')+code('reference','reference');
}
const proof=f=>`<p><code>${esc(f)}</code><small>SHA-256 · ${esc(M.hashes[f]||na)}</small></p>`;
function statuses(n){return ({0:'expiration',1:'succès',2:'invalidation',3:'double contact'})[n]??'censuré ou lacune'}
function outcome(d){
 const results=M.tables.labels?.filter(l=>l.t===d.t)||[];
 return details('Issue observée depuis une entrée virtuelle',hint('Rétrospectif · déplacement depuis l’ouverture théorique, même si le moteur s’est abstenu. Un double contact laisse l’ordre inconnu.')+table(['Sens','Début','Potentiel observé','Cause 14 j','4 h','12 h','24 h','72 h','7 j','14 j','28 j'],results.map(z=>[sign(z.side),utc(z.fill_time),fmt(z.potential),z.cause,...[240,720,1440,4320,10080,20160,40320].map(h=>statuses(z['status_'+h]))]))+proof(M.paths.labels))
}
function paired(x,book){
 const b=book.baskets.find(q=>q.basket_id===x.basket_id);
 const ll=book.lines.filter(l=>l.basket_id===x.basket_id);
 const id='T'+x.transition_id+' · '+x.policy;
 return grid(card(id+' · 1. Liquidation',`<p>Panier ${x.basket_id} · ${sign(x.side)}. Sortie demandée à ${utc(x.t)}. ${why(x.exit_reason)}.</p>`+
 stats([['Retour à zéro',utc(x.liquidation_time)],['Coûts du panier',fmt(b?.fees)],['Solde',fmt(x.flat_equity)],['Net du panier',fmt(b?.net)]])+
 table(['Ligne','Sortie','Prix','Net'],ll.map(l=>[l.line_id,utc(l.exit_time),fmt(l.exit_price),cash(l.net)]),i=>act('line',ll[i].line_id))+btn('Preuve de sortie','jump',x.t)),
 card(id+' · 2. Nouvelle décision',`<p>${utc(x.decision_time)} · ${x.event==='special'?'spéciale':'ordinaire'}. ${x.motif} · ${sign(x.signal)}. Confirmation M15 ${desc(x.lower)}.</p><b>${eventName(x)} · ${why(x.reason)}</b>`+
 stats([['P / seuil',pct(x.p)+' / '+pct(x.threshold)],['Risque',fmt(x.risk)],['Référence',fmt(x.reference)],['Nouvelle entrée',utc(x.fill_time)],['Nouveau prix',fmt(x.entry_price)],['Délai en min',fmt(x.delay_minutes)],['Frais',fmt(x.fees)],['Net ultérieur',fmt(x.net)]])+btn('Preuve de réanalyse','jump',x.decision_time)))
}
function switches(){
 const all=B.transitions.filter(q=>S.filter==='all'||(S.filter==='first'?q.event==='special':q.action===S.filter));
 const x=all.find(q=>q.decision_time>=S.t)||all.at(-1);
 if(!x)return card('Après liquidation',switchControls()+hint('Aucune réévaluation de ce type dans cette trajectoire.'));
 const linked=B.transitions.filter(q=>q.transition_id===x.transition_id);
 return card('Après liquidation',switchControls()+hint('Chaque paire relie le portefeuille liquidé à la première décision sélectionnée à partir du curseur, ou à la dernière disponible. Cliquer sur une ligne pour suivre la transition.'))+paired(x,B)+
 card('Suivi de T'+x.transition_id,transitionTable(linked)+details('Source et exécution',proof('reports/v3_vol25/comparaisons/transitions.csv')+provenance(S.scope,'transitions')+pre(x)))+
 card('Autres réévaluations · '+fmt(all.length),pagination(all,transitionTable));
}
const switchControls=()=>row(sel('filter','Issue',[['all','Toutes'],['first','Réanalyses spéciales'],['WAIT','Attentes'],['REVERSE','Inversions'],['BUY','Achats ordinaires'],['SELL','Ventes ordinaires']],S.filter));
function transitionTable(rows){return table(['Lien','Liquidation','Réexamen','Motif','P','Action','Justification','Exécution','Panier suivant'],rows.map(r=>['T'+r.transition_id,utc(r.liquidation_time),utc(r.decision_time),r.motif,pct(r.p),eventName(r),why(r.reason),utc(r.fill_time),r.next_basket_id]),i=>act('selectTime',rows[i].decision_time))}
async function inputs(t){
 const f=(await shard('features',t))[0];
 if(!f)return hint('Pas de vecteur multi-échelle pour cet instant. Le signal de réanalyse suit les variations M1.');
 const fields='body upper lower streak range compression accel breakout failed_breakout drawdown drawdown_bars rebound rebound_bars speed rel_range volatility'.split(' ');
 const rows=units.map(u=>[u,utc(f[u+'_available']),...fields.map(q=>f[u+'_mask']?fmt(f[u+'_'+q],5):'—'),f['partial_'+u+'_mask']?'oui':'—']);
 return hint('Cliquez sur une unité pour ouvrir les chandeliers. Descripteurs normalisés et amplitude brute. La référence emploie les variations M1 et les canaux H4. Les 21 branches servent aux méthodes complémentaires.')+
 table(['Unité','Clôture','Corps','Mèche +','Mèche −','Série','Étendue','Compression','Accélération','Cassure','Échec','Repli','Durée','Reprise','Durée','Vitesse','Relatif','Volatilité','Partielle'],rows,i=>act('tf',units[i]))+
 details('Toutes les variables, dont préfixes partiels',pre(f))+proof('artifacts/v3_vol25/data/features.parquet')
}
async function models(d){
 const key=d.fold+'-'+S.seed,stack=M.models[key];
 let base=card('Signal effectivement utilisé · référence déterministe',evidence(d,B.decisions.findLast(x=>x.t<d.t))+outcome(d)+details('Fonctions et empreintes',provenance()));
 if(d.event==='ordinary')base+=card('Unités déterminantes',await inputs(d.t))+archives(d);
 if(!stack||!stack.includes('atelier')||d.event!=='ordinary')return base+card('Méthodes complémentaires',hint('Aucune estimation archivée alignée sur cette décision et cette graine.'));
 const lookup=async k=>stack.includes(k)?(await shard(k+'-'+key,d.t)).filter(x=>x.side===S.dir):[];
 const [scores,peers,branches,risks,amp,tests]=await Promise.all(['atelier','neighbors','branches','risques','amplitudes','precision'].map(lookup));
 const ops=row(sel('seed','Graine',[42,137],S.seed),sel('dir','Sens',[[1,'Hausse'],[-1,'Baisse']],S.dir));
 if(!scores.length)return base+card('Comparaisons',ops+hint('Pas de prévision sur cette H4 incomplète ou exclue.'));
 const methods=[...new Set(scores.map(z=>z.method))];
 const selected=methods.includes(S.method)?S.method:methods[0];
 const z=scores.find(q=>q.method===selected);
 const scorecard=card('Expérience '+key+' · hors grille principale',ops+row(sel('method','Méthode',methods,selected))+
 stats([['Score brut',fmt(z.raw,6)],['Probabilité',pct(z.probability)],['Seuil',pct(z.threshold)],['Décision',sign(z.signal)],['Régime',z.regime]])+
 forecastProof(selected,d.fold)+details('Comparer toutes les méthodes',table(['Méthode','Brut','P calibrée','Seuil','Sens'],scores.map(q=>[q.method,fmt(q.raw,6),pct(q.probability),pct(q.threshold),sign(q.signal)]),i=>act('method',scores[i].method)))+
 details('Calculs et provenance',proof('artifacts/v3_vol25/models/'+key+'/atelier.parquet')+code('forecast_eval','evaluate')+code('forecast_archives','archive')+code('forecast_math','calibrate')+code('forecast_data','nearest')+code('forecast_math','dtw')+code('forecast_net','predict')+pre(z)));
 const dist=card('Amplitude et durée estimées',records(amp,'method q10 q50 q90 mae10 mae50 mae90')+details('Risques concurrents par horizon en minutes',records(risks,'method horizon_min success adverse survival'))+
 details('Précision numérique par processeur',records(tests,'method precision cpu64 gpu p_cpu64 p_gpu gap near changed')));
 const ab=branches.filter(x=>x.method===S.net);
 const panel=card('Effet du retrait d’une unité',row(sel('net','Réseau',['multi','multi_partial'],S.net))+hint('Ablation locale exacte en entrée du réseau. L’attention décrit la répartition des poids et ne mesure pas un effet causal.')+
 table(['Retrait','Poids','P sans','Écart','Δ médiane favorable','Δ médiane adverse','Sens modifié'],ab.map(r=>[r.omit,fmt(r.attention,4),pct(r.probability),pct(r.delta),fmt(r.delta_q50),fmt(r.delta_mae50),r.changed?'oui':'non']),i=>act('tf',ab[i].omit)));
 const kinds=[...new Set(peers.map(v=>v.method))];
 const which=kinds.includes(S.near)?S.near:kinds[0];
 const n=peers.filter(x=>x.method===which);
 let neighbor=hint('Aucun voisin admissible.');
 if(n.length){
  const r=n.find(q=>q.rank===S.rank)||n[0];
  const tf=['euclidean','dtw'].includes(which)?'H4':'M1';
  const all=await get('bar-'+tf),count=tf==='H4'?12:60;
  const pair=grid(candles(all,tf,d.t,count,[],[],'peerChart',null,true),candles(all,tf,r.ref_t,count,[],[],'peerChart',null,true));
  neighbor=row(sel('near','Distance',kinds,which))+hint('Préfixe courant à gauche, voisin '+r.rank+' à droite. Repère comparatif '+tf+' · '+utc(r.ref_t)+'. Distance '+fmt(r.distance,7)+'. Issue connue le '+utc(r.known_at)+' UTC. Les méthodes M1 sont illustrées sur la dernière heure.')+pair+
  table(['Rang','Référence','Distance','Groupe','Issue','Potentiel','Adverse'],n.map(q=>[q.rank,utc(q.ref_t),fmt(q.distance,6),q.group,statuses(q.status),fmt(q.potential),fmt(q.mae)]),i=>act('rank',n[i].rank))+
  details('Variables du voisin sélectionné',pre(r)+(tf==='H4'?await inputs(r.ref_t):await peerFeatures(r)))+proof('artifacts/v3_vol25/models/'+key+'/neighbors.parquet');
 }
 return grid(scorecard,dist)+card('Voisins, y compris les échecs',neighbor)+panel+base;
}


function archives(d){
 const current=M.tables.patternRows?.filter(x=>x.t===d.t)||[];
 const all=M.tables.patterns?.filter(x=>x.sample==='all')||[];
 const catalog=M.tables.catalog?.filter(x=>x.start_time<=d.t&&x.end_time>=d.t)||[];
 return card('Motifs et contre-exemples',hint('Évaluation rétrospective, distincte du signal. Cliquez sur un motif pour examiner les cas contemporains ou opposés et les observations historiques.')+
 table(['Motif','Sens','Actif ici','Succès','Cas','Épisodes','Contraires','12–16 k','Calmes','Δ net','p Holm'],all.map(x=>[x.pattern,sign(x.side),current.find(y=>y.side===x.side)?.[x.pattern]?'oui':'—',x.wins,x.n,x.events,x.opposite,x.medium,x.quiet,fmt(x.net_delta),fmt(x.net_holm,5)]),i=>act('pattern',M.tables.patterns.indexOf(all[i])))+
 details('Hors vidéos, sensibilités et détection',records(M.tables.patterns?.filter(x=>x.sample!=='all'))+records(M.tables.horizons)+records(M.tables.detection)))+
 card('Tendance principale et sous-mouvements',hint('Les pivots, extrêmes et amplitudes sont connus après coup. La confirmation marque la première identification. Les crochets de temps se chevauchent selon les échelles.')+
 table(['Échelle','Sens','Lien','Départ','Confirmation','Fin','Amplitude','Repli min','Repli max'],catalog.map(x=>[x.mode+' · '+x.level,sign(x.side),x.relation,utc(x.start_time),utc(x.confirm_time),utc(x.end_time),fmt(x.amplitude),fmt(x.max_recoil_lower),fmt(x.max_recoil_upper)]),i=>act('catalog',M.tables.catalog.indexOf(catalog[i])))+proof(M.paths.catalog));
}
function patternDetail(n){
 const row=M.tables.patterns[n];
 const samples=M.tables.patternRows.filter(x=>x.side===row.side&&x[row.pattern]&&(row.sample==='all'||x.outside));
 return modal(row.pattern+' · '+sign(row.side),hint('Les effectifs dépendent du filtre de résolution. Les observations incluent les cas censurés et les échecs.')+
 table(['Décision','Régime','P','Issue','Épisode','Potentiel connu','Net'],samples.map(x=>[utc(x.t),x.regime,pct(x.p),x.outcome,x.episode,fmt(x.known_potential),fmt(x.net)]),i=>act('historical',samples[i].t))+pre(row)+proof(M.paths.patternRows));
}


function forecastProof(method,year){
 const choose=(k,all=false)=>(M.tables['forecast_'+k]||[]).filter(x=>x.year===year&&x.seed===S.seed&&(x.side===undefined||x.side===S.dir)&&(all||x.method===method));
 const rows=choose('previsions'),base=rows.find(x=>x.subset==='all');
 if(!base)return hint('Aucun diagnostic global archivé pour cette méthode.');
 const cal=choose('fiabilite').filter(x=>x.subset==='all'&&x.count>0);
 let display=stats([['Cas résolus',fmt(base.resolved)],['Alertes',fmt(base.alerts)],['Précision',pct(base.precision)],['Couverture',pct(base.coverage)],['Brier',fmt(base.brier,6)],['Rappel / épisode',pct(base.recall)]]);
 if(cal.length)display+=graph([{name:'Taux observé',c:ink,pts:cal.map(r=>[r.mean_score,r.rate,'cal',r.bin,'Classe '+r.bin+' · '+r.wins+' / '+r.count+' · '+pct(r.rate)])}],{diag:true,dots:true,xmin:0,xmax:1,lo:0,hi:1,title:'Calibration',xname:'Probabilité moyenne'});
 return details('Diagnostics de validation · '+method,display+
 hint('Après révélation seulement. La diagonale représente une fréquence observée identique à la probabilité annoncée. Une petite classe peut rester très incertaine.')+
 records(rows)+records(choose('effets'))+records(choose('survie'))+
 details('Régimes filtrés et lissés après coup',records(choose('regimes',true)))+proof(M.paths.forecast_previsions));
}
async function peerFeatures(r){
 if(!M.hashes['artifacts/v3_vol25/studio/neighbors.parquet'])return hint('Descripteurs du voisin non publiés.');
 const f=(await shard('refs',r.ref_t))[0];
 if(!f)return hint('Préfixe indisponible.');
 const fields=['body','upper','lower','ret','accel','compression','drawdown','volatility'];
 return table(['Unité','Corps','Mèche +','Mèche −','Rendement','Accélération','Compression','Repli','Volatilité'],units.map(u=>[u,...fields.map(k=>f[u+'_mask']?fmt(f[u+'_'+k],6):'—')]))+details('Variables complètes et partielles',pre(f))+proof('artifacts/v3_vol25/studio/neighbors.parquet');
}

