const pages={guide:'Visite',cover:'Couverture',families:'Familles',list:'Occurrences',veto:'Filtre V3',models:'Validation',book:'Carnet',proof:'Preuves'};
const alternates={one:'list',movement:'cover'};
const reasons={historique_incomplet:'Historique insuffisant',silence:'Aucun signal',oppose:'Signal opposé',effectif_insuffisant:'Cellule insuffisante',sous_seuil:'Probabilité ≤ 33 %',accepte:'Entrée acceptée'};
const desc={absent:'Absent',refused:'Refusé',accepted:'Accepté'};
const phase=p=>({avant_confirmation:'Avant confirmation',confirmation:'Dans les 4 h',tardif:'Tardive'})[p]||na;
const label=m=>m==='pilot'?'Pilote K8':m==='relative'?'Distance relative':m==='partial'?'Bougies partielles':m;
const type=m=>m.split('_')[0];
const methodInfo=m=>{
 if(m==='pilot')return 'K-means à huit groupes sur 20 M5, H1 et H4. Corps et mèches en amplitudes moyennes, trajectoire des clôtures normalisée. L’identifiant 0 correspond au groupe 1 du kit.';
 if(m==='relative')return 'Les distances 16 000 / prix sont rapportées à la volatilité réalisée sur 24 h et 7 jours.';
 if(m==='partial')return 'Variante sur les bougies en cours, construites uniquement avec les minutes disponibles.';
 if(type(m)==='simple')return 'Descripteurs de corps, mèches, position, accélération, replis et chronologie sur '+m.split('_')[2]+' bougies de '+m.split('_')[1]+'.';
 if(type(m)==='deep'){
  const a=m.split('_');return 'Encodeur '+a[1]+' · graine '+a[2]+' · 20 bougies par unité. Douze centres sur la découverte. '+(a[3]==='drop'?'Retrait de '+a[4]:a[3]==='only'?'Unité isolée '+a[4]:'Branches disponibles sur 21 unités.')+' Les groupes ne se correspondent pas nécessairement entre deux graines.';
 }
 if(type(m)==='shape')return 'Sous-séquence H4 discriminante, recherchée sur la découverte. La localisation et le seuil figurent dans la fiche de chaque occurrence.';
 return ({matrix:'Récurrences exactes avec exclusion des trajectoires voisines',dtw:'Alignement temporel sous contrainte, bande de quatre',hdbscan:'Groupes de densité et rattachement par médoïde et rayon, bruit conservé'})[type(m)]+' · '+m.split('_').at(-1)+' bougies H4.'
};
const reader=async k=>unpack(await get(k+'-'+S.run));
const coverData=()=>get('cover-'+S.run,'grid');
const gridData=async k=>unpack(await get(k+'-'+S.run,'grid'));
const unitsOf=m=>m.startsWith('simple_')?[m.split('_')[1],+m.split('_')[2]]:['H4',['matrix','dtw','hdbscan','shape'].includes(type(m))?+m.split('_').at(-1):20];
const filterYears=()=>sel('year','Année',[[0,'Toutes'],2020,2021,2022,2023,2024]);
const filterTests=()=>sel('year','Année',[[0,'Toutes'],2023,2024]);
function methodPicker(info){
 let all=unique(info.methods.map(type)).sort(), choices=info.methods.filter(m=>S.branch==='all'||type(m)===S.branch);
 return row(sel('branch','Approche',[['all','Toutes'],...all]),sel('method','Modèle',choices.map(m=>[m,label(m)])),sideSelect())
}
async function occurrences(){
 const [q,rows]=await Promise.all([get('cases-'+S.run+'-'+S.method),gridData('labels')]);
 const by=new Map(rows.filter(x=>x.side===S.side).map(x=>[x.t,x]));
 return unpack(q.observations).filter(x=>x.side===S.side).map(x=>({...by.get(x.t),...x}));
}
async function guide(info){
 const [v,rows,cover,f]=await Promise.all([reader('val'),gridData('labels'),coverData(),reader('fam')]);
 const test=v.find(x=>x.method==='pilot'&&x.minutes===20160&&x.target==='y'&&x.side===0&&x.year===0&&x.block_days===56&&x.candidate==='p'&&x.reference==='p_ctx');
 const ex=f.find(z=>z.side===1&&z.method==='pilot'&&z.ref_t>0&&z.family>=0);
 const path=ex?await bars(ex.ref_t,'H4',20):[];
 const group=rows.filter(z=>z.side===1&&z.part==='test'),valid=group.filter(z=>z.eligible);
 const count=unpack(cover.movements).filter(z=>z.mode==='hl'&&z.level==='8000').length;
 return title('Étude rétrospective　/　'+(S.run==='main'?'périmètre principal':'quarantaine élargie'),'Avant les 16 000 unités',
 'Quels motifs précèdent une hausse ou une baisse strictement supérieure à 16 000 unités de prix en 14 jours ? Explorez les mêmes dates avec et sans motif.')+
 grid(card('Le motif améliore-t-il la prévision ?',tag(S.run==='main'?'Test principal gelé':'Sensibilité exploratoire')+
  stats([['Δ Brier',fmt(test.effect,6)],['Jours observés',test.days],['Blocs de 56 j',test.blocks]])+
  '<p>Intervalle à 95 % '+range(test.lo,test.hi,x=>fmt(x,6))+'. Une valeur négative favorise les motifs.</p>'+
  hint(test.lo<=0&&test.hi>=0?'L’intervalle recouvre zéro. Aucun avantage établi sur ce contraste.':'Consultez les sensibilités pour juger la stabilité.',true)+
  row(btn('Lire la validation','page','models','go'),btn('Voir les preuves','page','proof')),'hero'),
  card('Un passé de découverte',candles(path,'H4',{narrow:true})+hint('Pilote K8 · '+fam(ex?.family)+' · disponibilité '+utc(ex?.ref_t)+' UTC. Exemple choisi dans la découverte, avant l’évaluation.')+row(btn('Explorer ce motif','example',ex?.family,'go'),'<a class="button" href="aveugle.html">Rejouer en aveugle ↗</a>')))+
 card('De l’historique au test',stats([['Jambes HL 8 000',count],['H4 historiques',fmt(cover.n)],['H4 en évaluation',fmt(group.length)],['Dates admissibles',fmt(valid.length)],['Suivis complets',fmt(test.n)],['Méthodes',info.methods.length]])+
 hint('Une jambe est un mouvement de pivot à pivot. Une fenêtre débute à une décision. Des fenêtres proches peuvent décrire la même trajectoire. Aucune donnée vidéo ne participe à ces calculs.')+source('events/catalogue.parquet, grid.parquet, validation.csv · pilot, y, 20 160 min, deux sens, blocs de 56 jours'))+
 tiles([['01 · Repérer','Suivez une jambe, son pivot et le délai de confirmation.','cover'],['02 · Comparer','Ouvrez une famille et révélez deux suites séparément.','families'],['03 · Décider','Étudiez les silences et les refus de la règle V3.','veto']].map(([k,s,p])=>card(k,'<p>'+s+'</p>'+row(btn('Ouvrir →','page',p)))))+
 hint('Chaque vue historique est rétrospective. Pour un exercice sans résultats préchargés, ouvrez directement aveugle.html dans une fenêtre neuve.')
}
const track=(a,b,n)=>`<div class="track"><i style="width:${100*a/Math.max(1,n)}%"></i><i style="width:${100*b/Math.max(1,n)}%"></i></div>`;
function classification(m){
 if(m.eligible_prior>0||m.eligible_early>0)return 'tôt';
 return m.eligible_late>0?'tard':'jamais'
}
async function cover(){
 const [c,lab]=await Promise.all([coverData(),gridData('labels')]);
 const all=unpack(c.movements).filter(x=>x.mode===S.mode&&x.level===S.level);
 const selected=all.filter(x=>x.side===S.side&&(!S.year||x.year===S.year));
 const metrics=ys=>{
   const rows=ys.filter(x=>x.timely!==false);
   const early=rows.filter(x=>classification(x)==='tôt').length,late=rows.filter(x=>classification(x)==='tard').length;
   return [rows.length,early,late,rows.length-early-late];
 };
 const [n,a,b,d]=metrics(selected);
 const hs=c.years.flatMap(y=>[-1,1].map(side=>{
   const z=lab.filter(x=>x.side===side&&x.year===y.year),m=all.filter(x=>x.side===side&&x.year===y.year);
   const e=z.filter(x=>x.eligible),q=e.filter(x=>x.complete);
   return [y.year,pdir(side),...metrics(m),fmt(z.length),fmt(e.length),q.length,q.filter(x=>x.y===1).length,e.filter(x=>x.y===1&&!x.complete).length,fmt(y.missing),fmt(y.excluded)]
 }));
 const ds=unpack(c.delays).filter(x=>x.mode===S.mode&&x.level===S.level&&x.year===S.year&&x.side===S.side);
 const clusters=unpack(c.access).filter(x=>x.target==='y'&&x.scope==='known'&&x.source==='confirmed'&&x.delay===1);
 const listed=selected.filter(m=>S.cond==='all'||classification(m)===S.cond);
 return title('01　/　Catalogue rétrospectif','De la jambe à l’occasion','Huit segmentations du même historique. Les mouvements et sous-mouvements se recouvrent. Les pivots restent inconnus à la décision.')+
 card('Accessibilité par clôture H4',row(sel('mode','Mesure',[['hl','Extrêmes M1'],['close','Clôtures']]),sel('level','Retournement',unique(unpack(c.movements).map(x=>x.level)).map(x=>[x,x==='atr3'?'3 × ATR':fmt(+x)])),sideSelect(),filterYears())+
 stats([['Au-delà de 16 000',n],['Tôt',a],['Tard',b],['Jamais',d]])+track(a,b,n)+
 hint('Vert · encore accessible avant confirmation ou dans les 4 h suivantes. Ocre · première occasion à partir de 4 h après confirmation. Gris · aucune fenêtre H4 admissible ne franchit le seuil à temps. Ces possibilités rétrospectives ne constituent pas des entrées du modèle.')+
 row(sel('cond','Accès',[['all','Tous'],'tôt','tard','jamais']),tag(listed.length+' mouvements'))+
 table(['ID','Début UTC','Confirmation','Relation','Amplitude','Accès','1re occasion','Période'],listed.map(z=>[z.movement_id,utc(z.start_time),utc(z.confirm_time),esc(z.relation),fmt(z.amplitude),classification(z),utc(z.eligible_first),utc(z.period)]),i=>act('mov',listed[i].movement_id))+
 hint('Ouvrez une ligne pour retrouver les bougies et les fenêtres liées.')+
 details('Décalages M1 depuis le pivot ou la confirmation',table(['Repère','Minutes','Jambes','Accessibles','Avant recul','Sans suivi'],ds.map(x=>[x.source==='confirmed'?'Confirmation':'Pivot rétrospectif',x.delay,x.n,x.enough,x.before_stop_14d,x.unobservable])))+
 source('events/coverage.csv, delays.csv, windows.parquet · events_catalogue · '+S.mode+' '+S.level))+
 card('Dénominateurs annuels · deux sens',table(['Année','Sens','Jambes','Tôt','Tard','Jamais','H4','Éligibles','Complètes','Succès','Acquis avant coupure','Trous min','Exclus min'],hs)+
 hint('La table annuelle conserve les deux sens. Les minutes retirées aux coupures incluent les bornes et d’éventuels trous concomitants. Les succès sur fenêtres complètes et ceux déjà acquis avant coupure sont séparés.')+
 details('Intervalles absents et frontières UTC',table(['Dernière clôture','Reprise','Minutes','Origine'],c.gaps.map(([a,b,n,k])=>[utc(a),utc(b),fmt(n),k])))+
 details('Préfixes disponibles sur 21 unités',table(['Partition','Unité','Profondeur','Complètes','Grille'],unpack(c.scales).map(z=>[z.part,z.unit,z.depth,z.n_closed,z.n_grid])))+
 source('grid.parquet, m1.parquet, quarantine.json, scales/coverage.csv'))+
 card('Périodes M1 disjointes · HL 8 000',hint('Union temporelle des succès connus, tous les ans et les deux sens confondus, indépendamment du filtre ci-dessus. Les fenêtres se chevauchent au sein de chaque période.')+
 stats([['Périodes',clusters.length],['Fenêtres',fmt(sum(clusters,'windows'))],['Accès après confirmation',clusters.filter(x=>x.legs>0).length]])+
 table(['Début','Fin','Fenêtres','Épisodes','H4 éligibles','Jambes accessibles'],clusters.map(x=>[utc(x.cluster),utc(x.last),x.windows,x.episodes,x.h4_eligible,x.legs]))+
 source('events/cluster_access.csv · y, known, confirmed, délai 1 minute'))
}
async function movement(){
 const [c,w,cat]=await Promise.all([coverData(),gridData('windows'),gridData('cat')]);
 const m=cat.find(x=>x.movement_id===S.mov);
 if(!m)return hint('Mouvement absent du périmètre.')+btn('Retour','page','cover');
 const a=w.filter(x=>x.movement_id===S.mov);
 const b=await bars(m.start_time,S.unit,200),u=await bars(m.end_time+60,'H4',200,m.start_time-12*14400);
 const children=cat.filter(x=>x.parent_id===m.movement_id);
 return title('Catalogue rétrospectif　/　'+m.mode+' '+m.level,'Mouvement '+S.mov+' · '+pdir(m.side),'Les extrêmes de la minute du pivot sont observés après son ouverture. Le passé affiché s’arrête avant cette minute.')+
 row(btn('← Catalogue','page','cover'),m.parent_id>=0?btn('Parent '+m.parent_id,'mov',m.parent_id):'',...children.map(z=>btn('Sous-mouvement '+z.movement_id,'mov',z.movement_id)))+
 card(esc(m.relation)+' · '+utc(m.start_time)+' → '+utc(m.end_time),stats([['Amplitude',fmt(m.amplitude)],['Durée · min',fmt(m.duration)],['Vitesse / min',fmt(m.speed)],['Repli maximal',fmt(m.max_recoil_upper)],['Confirmation',utc(m.confirm_time)]])+
 zoom(false)+candles(windowBars(b),S.unit)+
 details('Trajectoire rétrospective · jusqu’à 200 H4',candles(u,'H4',{marks:[[m.start_time,'Pivot',gold],[m.confirm_time,'Confirmation',blue],[m.cross_time,'Seuil',mint]]})+pre(m)))+
 card('Décisions pendant le mouvement',hint('Ouvrez une décision de 2023 ou 2024 pour examiner le modèle. Les autres années sont réservées à la découverte ou à la calibration.')+
 table(['Décision UTC','Accès H4','Phase','Référence','Reste au pic','Franchi à temps','Avant recul'],a.map(z=>[utc(z.t),yes(z.eligible),phase(z.phase),fmt(z.entry),fmt(z.remaining),yes(z.timely),yes(z.before_adverse)]),j=>act('inspect',[a[j].t,m.side,m.part].join(',')))+
 source('events/catalogue.parquet, events/windows.parquet · movement_id '+m.movement_id))
}

function familyCard(z){
 return stats([['Suivis complets',z.n+' / '+z.total],['Succès / échecs',z.hits+' / '+z.failures],['Périodes gagnantes',z.episodes],['Taux observé',pct(z.rate)],['Témoin apparié',pct(z.control_rate)],['Sans témoin',z.unmatched]])+
 hint('IC 95 % du taux '+range(z.lo,z.hi)+' · '+z.matched+' paires · taux apparié '+pct(z.matched_rate)+' · écart '+pct(z.lift)+' '+range(z.lift_lo,z.lift_hi)+'.')+
 hint('Statut · '+esc(z.status.replaceAll('_',' '))+' · p corrigée '+fmt(z.p_holm,4)+' · '+z.cal_n+' cas de calibration.')+
 details('Alertes, incertitude et valeurs exactes',stats([['Couverture',pct(z.coverage)],['Prévision moyenne',pct(z.mean_p)],['Précision',pct(z.precision)],['Rappel',pct(z.recall)],['Alertes distinctes',z.alert_unique],['Fausses / semaine',fmt(z.false_per_week)]])+pre(z))
}
async function families(info){
 const [f,obs,por]=await Promise.all([reader('fam'),occurrences(),get('portrait-'+S.run)]);
 const portraits=unpack(por.portraits).filter(x=>x.method===S.method),stages=unpack(por.etapes_retrospectives).filter(x=>x.method===S.method&&x.side===S.side),horizons=unpack(por.horizons_familles).filter(x=>x.method===S.method&&x.side===S.side);
 const a=f.filter(x=>x.method===S.method&&x.side===S.side);
 if(S.sort==='family')a.sort((a,b)=>a.family-b.family);
 else a.sort((a,b)=>(b[S.sort]??-Infinity)-(a[S.sort]??-Infinity));
 const [unit,n]=unitsOf(S.method),z=info.stability.find(x=>S.method.startsWith('deep_'+x.method+'_'));
 let cards=await Promise.all(a.map(async x=>{
   const sample=await bars(x.ref_t,unit,n);
   const errors=obs.filter(q=>q.full&&q.family===x.family&&q.y===0),periods=unique(errors.map(q=>utc(q.t).slice(0,7)));
   const pt=portraits.find(q=>q.family===x.family),years=stages.filter(q=>q.family===x.family),hm=horizons.filter(q=>q.family===x.family);
   const description=details('Portrait et trajectoires',hint('Descripteurs de découverte · '+(pt?.unit||na)+' × '+(pt?.depth||na))+stats([['Corps signé',fmt(pt?.body)],['Mèche haute',fmt(pt?.upper)],['Mèche basse',fmt(pt?.lower)],['Compression',fmt(pt?.compression)],['Accélération',fmt(pt?.acceleration)],['Repli',fmt(pt?.drawdown)]])+
    hint('Catégories rétrospectives sur les dates ultérieures. Une reprise peut aussi appartenir à une autre colonne.')+
    table(['Année','Tôt','À temps','Tard','Reprises','Après recul'],years.map(y=>[y.year,y.early,y.on_time,y.late,y.resumption,y.after_stop]))+
    table(['Horizon','Suivis','Succès larges','Avant recul'],hm.map(h=>[H.find(e=>e[0]===h.minutes)?.[1],h.n,h.wide_hits,h.before_stop]))+source('portraits.csv, etapes_retrospectives.csv, horizons_familles.csv'));
   return card('',spread('<h2>'+fam(x.family)+'</h2>',tag(x.status.replaceAll('_',' ')))+
     (sample.length?'<div class="spark">'+candles(sample,unit,{mini:true})+'</div>'+hint('Découverte · '+unit+' · '+utc(x.ref_t)+' UTC'):hint('Aucun représentant de découverte disponible.'))+
     familyCard(x)+description+hint('Mois d’échec · '+(periods.join(', ')||na))+
     row(btn('Occurrences','family',x.family,'go'),x.opposite_available>0?btn('Comparer deux suites','pairExample',x.family):''))
 }));
 return title('02　/　Exploration hors ajustement','Les familles de motifs','Chaque vignette montre un représentant issu du passé de découverte. Les fréquences portent sur des dates ultérieures et les fenêtres se chevauchent.')+
 card('',methodPicker(info)+row(sel('sort','Classement exploratoire',[['family','Identifiant'],['n','Suivis complets'],['lift','Écart au témoin'],['failures','Échecs']]),tag(a.length+' groupes ou masques'))+
   hint(methodInfo(S.method))+hint('Les intervalles sur 56 jours sont descriptifs. L’absence de témoin ou un petit nombre de blocs limite les comparaisons. Ce classement ne modifie aucune sélection.')+
   (z?hint('Stabilité entre graines · indice de Rand ajusté '+fmt(z.ari_test,3)+' sur '+z.n_test+' dates pour l’encodeur complet.',true):'')+
   source('familles.csv, occurrences.parquet · '+S.method+', sens '+S.side+' · stats_pairs.annotate'))+tiles(cards)
}
function selectCases(all){
 return all.filter(z=>(S.family==null||z.family===S.family)&&(!S.year||z.year===S.year)&&
   (S.scope==='all'||S.scope==='full'&&z.full||S.scope==='eligible'&&z.eligible||S.scope==='cut'&&z.eligible&&!z.complete||S.scope==='excluded'&&!z.eligible)&&
   (S.result==='all'||S.result==='yes'&&z.y===1||S.result==='no'&&z.y===0||S.result==='unknown'&&z.y<0||S.result==='reversal'&&z.y===1&&z.race===2||S.result==='near'&&z.mfe>=12000&&z.mfe<=16000||S.result==='opposite'&&z.opposite_t>0||S.result==='alert'&&z.alert_unique)&&
   (S.v3==='all'||S.v3===z.v3||S.v3===z.v3_reason)&&(!S.query||utc(z.t).includes(S.query)||String(z.t).includes(S.query)))
}
const refusal=q=>esc(reasons[q.v3_reason]||q.v3_reason);
function filters(){
 return row(filterTests(),sel('scope','Fenêtre',[['full','Admissible et complète'],['eligible','Admissible'],['cut','Suivi interrompu'],['excluded','Hors analyse'],['all','Toutes']]),
   sel('result','Issue',[['all','Toutes'],['yes','Succès'],['no','Échec'],['unknown','Censure'],['reversal','Succès après recul'],['near','12 000 à 16 000'],['opposite','Avec contre-exemple'],['alert','Alerte distincte']]),
   sel('v3','Signal V3',[['all','Tous'],...Object.entries(desc),...Object.entries(reasons)]),
   '<label>UTC ou ID<input id="query" placeholder="2023-05" value="'+esc(S.query)+'" size="13"></label>',btn('Chercher','search'),btn('Réinitialiser','clear'))
}
async function cases(info){
 const veto=S.page==='veto';
 const [all,ff]=await Promise.all([occurrences(),reader('fam')]);
 const rows=selectCases(all),f=ff.find(z=>z.method===S.method&&z.family===S.family&&z.side===S.side);
 const box=veto?card('Décision isolée de première entrée',hint('Le signal exige des variations de même signe sur 60 et 240 minutes, et une variation H4 supérieure à 35 % de l’amplitude moyenne. La cellule historique doit dépasser 33 %. Aucun panier ni renforcement dans cette comparaison.')+
 table(['V3 · suivis complets','Dates','Succès larges','Succès avant recul','Alertes V4','Fausses alertes'],Object.keys(desc).map(k=>{
 const a=all.filter(x=>x.full&&x.v3===k),b=a.filter(x=>x.alert);
 return [desc[k],a.length,sum(a,'y'),a.filter(z=>z.race===1).length,b.length,b.filter(z=>z.y===0).length]
 }))+details('Cellules du filtre',pre(info.cells.filter(z=>z.side===S.side)))+source('scores/v3.parquet, scores/v3_cells.csv · structural.classify')):'';
 return title(veto?'03　/　Filtre historique':'02　/　Dates ultérieures',veto?'Ce que la V3 écartait':f?fam(S.family):'Les occurrences','Les choix par résultat sont des illustrations rétrospectives. Chaque ligne ouvre les bougies, les scores, la décision et les comparaisons.')+
 card('',methodPicker(info)+row(btn('← Familles','page','families'),f?btn('Toutes les familles','resetFamily'):'')+(f?familyCard(f):''))+box+
 card('Explorer les observations',filters()+stats([['Dates',fmt(rows.length)],['Succès connus',rows.filter(z=>z.y===1).length],['Échecs connus',rows.filter(z=>z.y===0).length],['Censures',rows.filter(z=>z.y<0).length],['Après invalidation',rows.filter(z=>z.y===1&&z.race===2).length]])+
 hint(timestamps(rows)+' · taux et statistiques de la fiche de famille calculés avant les filtres de consultation.')+
 table(['UTC','Famille','V3','Décision V3','P motif + contexte','P contexte','Large','Course','MFE','Jumelage','Suivi'],rows.map(x=>[utc(x.t),fam(x.family),desc[x.v3],refusal(x),pct(x.p),pct(x.p_ctx),outcome(x.y),race(x.race),fmt(x.mfe),x.opposite_t>0?'Deux suites':x.match_t>0?'Témoin':na,x.complete?'Complet':'Interrompu']),j=>act('one',rows[j].t))+
 source('occurrences.parquet · '+S.run+' · '+S.method+' · side '+S.side))
}
async function compare(z,q){
 if(!q)return hint('Aucun cas apparié satisfaisant les contraintes pour cette occurrence.',true);
 let pair=[z,q];
 const a=await Promise.all(pair.map(async x=>windowBars(await bars(x.t,S.unit))));
 let lim=a.map((data,i)=>limits(data,pair[i].price));
 const bounds=[Math.min(lim[0][0],lim[1][0]),Math.max(lim[0][1],lim[1][1])];
 return hint('Illustration choisie rétrospectivement. Les deux passés utilisent la même échelle en unités de prix par rapport à leur clôture de décision. Seul le bouton de chaque cas affiche sa suite.')+
  grid(...await Promise.all(pair.map(async(x,j)=>{
   const k=j?'B':'A';
   return card(k+' · '+utc(x.t),hint(fam(x.family)+' · P '+pct(x.p)+' · clôture '+fmt(x.price))+
    candles(a[j],S.unit,{narrow:true,base:x.price,bounds})+
    row(btn(S['reveal'+k]?'Replier '+k:'Révéler '+k,'revealPair',k,'go'))+(S['reveal'+k]?await future(x):''))
  })))
}
async function one(){
 const [all,parts,m,ww,c]=await Promise.all([occurrences(),get('parts-'+S.run,'prices'),get('cases-'+S.run+'-'+S.method),gridData('windows'),coverData()]);
 const z=all.find(q=>q.t===S.caseT);
 if(!z)return hint('Cette date est absente de ce périmètre.')+btn('Retour','page','list');
 const paired=all.find(q=>q.t===z[S.pair]);
 const loc=m.locations?unpack(m.locations).find(x=>x.t===z.t):null;
 const marks=loc?[[loc.start,'Début',blue],[loc.window_end,'Fin',mint]]:[];
 const other=async u=>candles(windowBars(await bars(z.t,u)),u,{narrow:true})+ohlcPart(parts[z.t]?.[u],z.t);
 const moves=ww.filter(w=>w.t===z.t&&w.side===S.side),cat=unpack(c.movements);
 const v3=card('Lecture V3',stats([['Signal',z.signal],['Variation 60 min',fmt(z.move60)],['Variation 240 min',fmt(z.move240)],['Seuil de force',fmt(.35*z.scale)],['P de la cellule',pct(z.v3_p)]])+
   hint(esc(z.motif)+' · '+refusal(z)+' · seuil strict 33 %. Une entrée tardive désigne une première ouverture après confirmation. Aucun renforcement n’est simulé par cette règle.')+
   table(['Mouvement','Mesure','Phase','Reste au pic','À temps'],moves.map(w=>{const k=cat.find(v=>v.movement_id===w.movement_id);return [w.movement_id,k?.mode+' '+k?.level,phase(w.phase),fmt(w.remaining),yes(w.timely)]}),i=>act('mov',moves[i].movement_id)));
 const price=await bars(z.t,S.unit);
 const compareBox=card('Deux passés, deux suites',row(sel('pair','Comparaison',[['opposite_t','Même famille · issue opposée'],['match_t','Témoin hors famille']]),tag('Rétrospectif'))+
   await compare(z,paired)+hint('Témoin hors famille · distance de contexte '+fmt(z.match_distance,4)+' · UTC '+utc(z.match_t)));
 const ref=await bars(z.ref_t,S.unit);
 return title('Observation rétrospective　/　'+esc(S.method)+'　/　'+fam(z.family),pdir(z.side)+' · '+utc(z.t)+' UTC','L’affectation et les probabilités sont figées à cette clôture. Le prix de référence et la suite sont observés ensuite.')+
 row(btn('← Retour','back'),btn('Occurrences de cette famille','family',z.family),btn('Carnet','ideaFocus'))+
 card('Au moment de décider',stats([['P augmentée',pct(z.p,2)],['Contexte seul',pct(z.p_ctx,2)],['Famille lissée',pct(z.p_family)],['Fréquence antérieure',pct(z.p_freq)],['Distance au motif',fmt(z.distance,4)],['Calibration',z.cal_n]])+
 hint(methodInfo(S.method))+hint((z.eligible?'Date admissible':'Hors analyse · '+(!z.context_ok?'passé insuffisant':'marge de suivi insuffisante'))+' · '+(z.cal_n?'calibration disponible':'repli vers la fréquence pour le taux de famille')+' · '+(z.alert?'alerte ≥ 50 %':'aucune alerte'))+
 stats([['Prix de décision',fmt(z.price)],['16 000 / prix',pct(z.ratio)],['Volatilité 24 h',pct(z.vol24)],['Volatilité 7 j',pct(z.vol7)],['Tendance 24 h',pct(z.trend24)]])+
 zoom()+candles(windowBars(price),S.unit,{marks})+ohlcPart(parts[z.t]?.[S.unit],z.t)+
 (loc?details('Segment reconnu · disponibilité '+utc(loc.available_at),pre(loc)):'')+
 details('Représentant de découverte · '+utc(z.ref_t),candles(windowBars(ref),S.unit))+
 details('Deux unités synchronisées',grid(card(sel('lower','Unité fine',cfg.units),await other(S.lower)),card(sel('upper','Contexte',cfg.units),await other(S.upper)))))+
 compareBox+grid(v3,card('Après la décision',S.revealA?(paired?hint('Suite du cas A visible dans la paire ci-dessus.') : await future(z)):btn('Révéler la suite A','revealPair','A')))+
 (S.revealA?card('Sept horizons · pilote K8',await horizon(z)+hint('Les probabilités sont estimées séparément pour chaque horizon du pilote, indépendamment de la famille affichée.')):'')+
 card('Origine de la mesure',source('occurrences.parquet · '+S.run+' / '+S.method+' / '+z.t+' / '+z.side+' · predict.batch, structural.classify, events_labels.scan, stats_pairs.annotate')+
 (S.revealA?details('Champs et dépendances',pre(z)):'')+details('Paramètres de régression par sens',pre(m.params)))+card('Mon observation',form())
}

function chartEffects(values){
 const a=values.filter(z=>z.lo!=null&&z.hi!=null);
 if(!a.length)return hint('Aucun intervalle disponible.');
 const w=innerWidth<600?350:760,h=44+a.length*31,r=Math.max(...a.map(z=>Math.max(Math.abs(z.lo),Math.abs(z.hi))),1e-6);
 const x=v=>112+(w-194)*(1+v/r)/2;
 let o=line(x(0),8,x(0),h-26,gold,'4 3',1.5);
 a.forEach((z,j)=>{
  const y=17+31*j,c=z.effect<0?mint:red;
  o+=txt(2,y+4,z.key)+line(x(z.lo),y,x(z.hi),y,c,'',2)+`<circle cx="${x(z.effect)}" cy="${y}" r="4" fill="${c}"/>`+txt(w-2,y+4,fmt(z.effect,5),'end',c)
 });
 return plot(w,h,o+txt(112,h-5,'Motif ←')+txt(w-82,h-5,'→ Contexte','end'),'Écart de Brier et intervalle apparié')
}
async function models(info){
 const v=await reader('val');
 const a=v.filter(z=>z.year===S.methodYear&&z.block_days===S.block&&z.candidate==='p'&&z.reference==='p_ctx');
 const b=a.filter(x=>x.target==='y'&&x.minutes===20160&&x.side===S.scoreSide);
 const rows=b.filter(x=>x.method===S.method||S.branch==='all'||type(x.method)===S.branch);
 const primary=a.filter(x=>x.method==='pilot'&&x.side===S.scoreSide);
 const methods=v.filter(x=>x.method===S.method&&x.block_days===S.block&&x.year===S.methodYear&&x.target==='y'&&x.minutes===20160);
 const detailsRows=methods.map(x=>[dir(x.side),x.candidate,x.reference,x.n,fmt(x.brier,6),fmt(x.base_brier,6),fmt(x.effect,6),pct(x.precision),pct(x.recall),pct(x.ece),fmt(x.p_holm,4)]);
 return title('Validation　/　'+(S.run==='main'?'étude principale':'sensibilité élargie'),'Mesurer l’apport du motif','Écart de Brier par journée, modèle augmenté moins contexte. Les valeurs négatives favorisent les motifs. Les différences ne mesurent aucun profit.')+
 card('Fenêtres appariées',methodPicker(info)+row(sel('methodYear','Période',[[0,'2023 et 2024'],2023,2024]),sel('block','Blocs en jours',[28,56,84]),sel('scoreSide','Contraste',[[0,'Deux sens'],[1,'Hausse'],[-1,'Baisse']]))+
 hint('Seule la ligne principale du pilote à 14 jours, deux sens et blocs de 56 jours sur le périmètre principal, est confirmatoire. Les autres contrastes sont exploratoires avec correction de Holm.')+
 chartEffects(a.filter(z=>z.method===S.method&&z.minutes===20160&&z.target==='y').map(z=>({...z,key:dir(z.side)})))+
 table(['Sens','Candidat','Témoin','Dates','Brier','Référence','Écart','Précision','Rappel','ECE','p Holm'],detailsRows)+
 hint('p · contexte augmenté. p_ctx · contexte seul. p_family · taux lissé. p_freq · fréquence. ECE · erreur absolue de calibration par classes.')+
 details('Sept horizons · K8',chartEffects(primary.map(z=>({...z,key:H.find(k=>k[0]===z.minutes)?.[1]+(z.target==='y'?' large':' course')})))+pre(primary)))+
 card('Méthodes · intervalles à 95 %',hint('Les méthodes sont regroupées par nom, sans sélection selon le score. Ouvrez une ligne pour explorer ses familles.')+
 table(['Approche','Dates','Jours','Blocs','Effectifs','Δ Brier','IC 95 %','p Holm','Puissance'],rows.map(x=>[esc(label(x.method)),x.n,x.days,x.blocks,fmt(x.effective),fmt(x.effect,6),range(x.lo,x.hi,n=>fmt(n,5)),x.primary?'principal':fmt(x.p_holm,5),esc(x.power)]),j=>act('choose',rows[j].method))+
 source('validation.csv · stats_methods.comparisons · stats_blocks.Blocks · '+S.block+' jours'))+
 card('Stabilité et calcul',table(['Réseau','Dates test','Rand ajusté'],info.stability.map(x=>[x.method,x.n_test,fmt(x.ari_test,4)]))+
 details('Distances, densités et contrôle exact',pre(info.diagnostics))+details('Précisions numériques des réseaux',pre(info.parity))+
 source('deep/stability.csv, deep/parity.csv, classic/diagnostics.csv · précision de référence'))
}
async function proof(info){
 const evidence=await get('evidence'),c=await coverData();
 return title('Documentation　/　Calcul local','Du fichier à la figure','Utilisez les identifiants UTC indiqués dans les fiches pour retrouver les observations dans les tableaux.')+
 card('Chaîne de calcul',table(['Étape','Fonction','Source ou sortie'],[
 ['Lecture purgée','source.prepare','m1.parquet, grid.parquet, quarantine.json'],['Préfixes','scales.native et forming','scales/bars_*.npy'],['Jambes et fenêtres','events_catalogue','events/catalogue.parquet et windows.parquet'],['Issues','events_labels.scan','events/labels.parquet'],['Familles','simple, classic et deep','assign.parquet'],['Choix interne','predict.internal','scores/oof.parquet et choice.json'],['Probabilités','predict.batch','scores/predictions.parquet'],['Filtre V3','structural.classify','scores/v3.parquet'],['Témoins','stats_pairs.annotate','occurrences.parquet et familles.csv'],['Contrastes','stats_methods.comparisons','validation.csv']])+
 source('src/vol25/v4/ · artifacts/v4_motifs/'+S.run+'/ · reports/v4_motifs/')+
 hint('Clés de jointure · run, method, family, t en secondes UTC et side égal à 1 ou −1. Les appartenances −2 sont indisponibles et −1 désigne le bruit. Le code de famille est indexé à partir de zéro.')+
 details('Exclusions et choix antérieurs',pre({bornesUTC:c.cuts.map(x=>x.map(utc)),plis:info.choice,protocole:info.protocol,previsions:info.freeze}))+details('Sources, volumes et SHA-256',pre(evidence)))+
 card('Fichiers locaux',row(...['familles.csv','occurrences.parquet','validation.csv','hors_signal_v3.csv','portraits.csv','retards_v3.csv','horizons_familles.csv','etapes_retrospectives.csv','stats_calibration.csv','simulation.csv','AUDIT.md','RETOUR_CHAT.md'].map(k=>'<a class="button" href="'+k+'">'+k+'</a>'))+
 row(...['PROTOCOLE','UNITES','EVENEMENTS','CLASSIQUES','RESEAUX','VALIDATION','ATLAS','REPRISE'].map(k=>'<a class="button" href="../../docs/v4_motifs/'+k+'.md">'+k+'</a>')))
}
function book(){
 const a=readLocal('notes',[]);
 return title('Carnet　/　Local','Mes observations','Les exercices en aveugle utilisent une page isolée. Exportez leurs notes directement depuis cette page.')+
 card('Nouvelle idée',form())+
 card('Historique du navigateur',table(['Date','Vue','Méthode','Décision','Révélé','Note'],a.map(x=>[esc(x.date),esc(x.mode),esc(x.methode),esc(x.instant),yes(x.revele),esc(x.hypothese)])))
}
async function content(){
 $('global').innerHTML=runSelect()+'<a class="button go" href="aveugle.html">▷ Rejeu aveugle</a>';
 $('nav').innerHTML='<div class="container row">'+Object.entries(pages).map(([id,k])=>btn(k,'page',id,id===(alternates[S.page]||S.page)?'active':'')).join('')+'</div>';
 let info=await get('index-'+S.run);
 return await ({guide,cover,movement,families,list:cases,veto:cases,one,models,proof,book})[S.page](info)
}
function resetFilters(){Object.assign(S,{family:null,result:'all',scope:'full',v3:'all',query:'',year:0,cond:'all'})}
function openCase(t){
 Object.assign(S,{page:'one',caseT:t,revealA:false,revealB:false,pair:'opposite_t',offset:0,note:''})
}
function command(cmd,v){
 if(cmd==='page'){
  resetFilters();Object.assign(S,{page:v,caseT:0,note:'',offset:0});
  if(v==='veto')S.v3='absent';
 }else if(cmd==='family'||cmd==='example'){
  resetFilters();if(cmd==='example')Object.assign(S,{branch:'all',method:'pilot',side:1});
  Object.assign(S,{page:'list',family:Number(v),scope:'all',caseT:0})
 }else if(cmd==='pairExample'){
  resetFilters();Object.assign(S,{page:'list',family:Number(v),result:'opposite'})
 }else if(cmd==='choose'){
  Object.assign(S,{method:v,page:'families',branch:'all'})
 }else if(cmd==='mov'){
  Object.assign(S,{page:'movement',mov:Number(v),offset:0});
 }else if(cmd==='one'){S.origin=S.page;openCase(Number(v))}
 else if(cmd==='inspect'){
   const [t,d,part]=v.split(',');
   if(part!=='test'){notify('Cette décision appartient à une partition antérieure.');return false}
   S.side=Number(d);S.origin='movement';openCase(Number(t))
 }else if(cmd==='back')S.page=S.origin||'list';
 else if(cmd==='resetFamily')S.family=null;
 else if(cmd==='search')S.query=$('query').value.trim();
 else if(cmd==='clear')resetFilters();
 else if(cmd==='ideaFocus'){$('idea').focus();return false}
 else if(cmd==='revealPair')S['reveal'+v]=!S['reveal'+v];
 else return false;
 return true
}
function change(id){
 if(id==='branch')S.method=S.branch==='all'?'pilot':S.branch==='deep'?'deep_ae_42':S.branch==='simple'?'simple_H4_20':S.branch==='shape'?'shape_up_H4_20':['matrix','dtw','hdbscan'].includes(S.branch)?S.branch+'_H4_20':S.branch;
 if(['branch','method'].includes(id))S.family=null;
 if(id==='pair')S.revealA=S.revealB=false;
 if(id==='run'){if(S.page==='one')S.page='list';if(S.page==='movement')S.page='cover';S.caseT=0}
}

