const title=(h,n)=>`<h1>${h}</h1><p class="sub">${n}</p>`;
const sum=(xs,k)=>xs.reduce((a,x)=>a+x[k],0), cnt=(xs,fn)=>xs.filter(fn).length;
const how=(file,mod,fn)=>details('Calcul, source et reproduction',proof(file,'','python -m vol25.audit.'+(M.code[mod]?.path.includes('audit/')?mod:'assets')+' && python -m vol25.audit.publish')+code(mod,fn));
const reportLinks=()=>row('<a href="lots/index.html">Lots pour l’Atelier</a>','<a href="../../../ATELIER_VOL25.html">Maquette originale · contient deux démos fictives</a>','<a href="verticale.html">Première vérification</a>','<a href="../research/index.html">Rejeu H4 V2</a>','<a href="../../../artifacts/v2_16000/research/families/index.html">Fiches V2</a>','<a href="../../../artifacts/v2_16000/tab_tests/research/index.html">Voisins V2</a>','<a href="RAPPORT.md">Audit scientifique</a>');
function dlFilters(){
 return `<div class="row">${sel('key','Année · graine',Object.keys(M.folds),S.key)}${sel('name','Scénario',[...new Set(['consensus','rule_breakout','v1_32',...F.signals])],S.name)}${sel('dir','Sens',[[0,'Les deux'],[1,'Achat'],[-1,'Vente']],S.dir)}
 ${sel('group','Transactions',[['all','Toutes'],['common','Communes aux graines'],['unique','Propres à la graine'],['won','Net > 16 000'],['cross','Franchi puis rendu'],['lost','Perte nette']],S.group)}<i></i>${btn('Effacer les filtres','clear')}</div>`
}
function journal(){
 const x=chosen(),n=x.length,days=F.year===2024?366:365;
 const matrix=[true,false].map(v=>[v?'◆ Franchi':'Non franchi',...[true,false].map(y=>btn(cnt(x,z=>!!z.crossed===v&&!!z.realized===y),'matrix',+v+'|'+(+y)))]);
 const cal=F.cal.logit.down,all=M.books.filter(z=>z.name===S.name&&z.side===S.dir);
 const intro=title('Du signal au résultat',`${utc(stamp(0))} → ${utc(stamp(F.n-1))} UTC · ${fmt(F.n)} minutes · ${days} jours calendaires · Prix affiché provisoire · Coût unique 100 par aller-retour`)+
 stats([['Positions filtrées',fmt(n)],['◆ Brut > 16 000',cnt(x,z=>z.crossed)],['Net > 16 000',cnt(x,z=>z.realized)],['Net / jour',cash(sum(x,'net')/days)],['Net cumulé',cash(sum(x,'net'))]])+
 `<p>${selectedMembers().length&&S.name!=='uncalibrated'?'Calibration gelée · bloc baisse '+cal.positives+'/'+cal.n:'Calibration non appliquée à la règle ou au score brut'}. Les graines partagent le même historique. Les exemples guidés ne déterminent aucun dénominateur.</p>`;
 const cloud=graph([{name:'MFE / net · unité de prix',c:mint,pts:x.map(z=>[z.mfe,z.net,'trade',z.id,z.id+' · '+fmt(z.mfe)+' / '+fmt(z.net)])}],{dots:true,diag:true,limits:[16000],mark:16000,xmax:Math.max(18000,...x.map(z=>z.mfe)),hi:Math.max(18000,...x.map(z=>z.mfe)),title:'Excursion et résultat',xname:'Excursion favorable'});
 const panel=card('Franchissement × gain conservé',table(['Pendant la position','Net > 16 000','Net ≤ 16 000'],matrix)+
 '<p>Chaque cellule ouvre ses transactions. Le franchissement exige une excursion brute strictement supérieure à 16 000 pendant la position. Le net tient compte de la liquidation et du coût.</p>'+
 row(btn('Abstentions','scan','neutral'),btn('Succès sans signal','scan','missed'),btn('Signaux sans entrée','scan','refused'),btn('Toutes les minutes','scan','all')));
 return intro+grid(panel,card('Excursion favorable et net réalisé',cloud))+
 card('Transactions simulées · '+n,tradeTable(x.slice(S.offset,S.offset+100))+pager(x.length,S.offset,'ledger'))+
 card('Quatre essais complets · '+S.name,records(all,'year seed trades days crossed realized gross cost net net_per_day never_cross_losses',j=>act('fold',all[j].year+'-'+all[j].seed))+hint('Le tableau de référence conserve toutes les positions du sens sélectionné. Sélectionnez une ligne pour ouvrir son journal.'))+
 card('Visite guidée · consensus 2024 · graine 42',row(btn('1 · Gain','trade','2024-42-15'),btn('2 · Perte','trade','2024-42-0'),btn('3 · Abstention','demo'))+
 '<p>Avancez à la décision. Examinez le calcul, proposez une idée, puis révélez la suite. Ces trois exemples ont été choisis après examen des résultats.</p>'+reportLinks())+sources()+how(A+'accounts/summary.csv','accounts','compute')
}
function pager(n,start,cmd){
 return n>100?row(start?btn('← 100',cmd,Math.max(0,start-100)):'',fmt(start+1)+'–'+fmt(Math.min(start+100,n))+' sur '+fmt(n),start+100<n?btn('100 →',cmd,start+100):''):''
}
let scanState;
async function scan(kind,method=S.name,d=S.dir||-1,bin=-1,threshold=null){
 const edge=await get('edge-'+F.year+'-'+side(d),Int32Array);
 const ids=[],filled=new Set(T.filter(x=>x.name===method).map(x=>x.decision));
 const prob=F.th[method]?await get('prob-'+S.key+'-'+method,Float32Array):null;
 const scores=i=>prob?.[2*i+(d>0?1:0)];
 for(let i=0;i<F.n;i++){
 const z=signal(i,method),s=edge[3*i+1],valid=s>=0&&s<3;
 if(kind==='neutral'&&z!==0||kind==='missed'&&(s!==1||z===d)||kind==='refused'&&(!z||filled.has(i))||kind==='bin'&&(!valid||Math.min(9,Math.floor(10*scores(i)))!==bin)||kind==='threshold'&&(!valid||scores(i)<threshold)||kind==='signaled'&&z!==d)continue;
 if(['all','refused'].includes(kind)&&S.dir&&z!==S.dir)continue;
 ids.push(i)
 }
 scanState={ids,method,d,edge,scores,kind};listScan(0)
}
function listScan(start){
 const {ids,method,d,edge,scores,kind}=scanState,z=ids.slice(start,start+100);
 modal(method+' · '+fmt(ids.length)+' minutes',`<p>${S.key} · étiquette future ${sign(d)} · ${kind}. Les scores affichés ici sont les float32 de l’évaluation. Pour la décision, ouvrir la ligne.</p>`+
 pager(ids.length,start,'scanpage')+table(['ID global ↗','Clôture UTC','Signal','Score','Résolution','Groupe'],z.map(i=>[F.start+i,utc(stamp(i)),sign(signal(i,method)),fmt(scores(i),9),stateName(edge[i*3+1]),edge[i*3+2]>0?edge[i*3+2]:'—']),j=>act('minute',method+'|'+z[j]))+proof(F.base+'/signals.parquet'))
}
function gainPath(x,span,c,name){
 const n=x.b-x.a+1,pts=[];
 for(let a=0;a<n-1;a+=Math.max(1,Math.floor(n/125))){
 let g=F.start+x.a+a,t=rawTime(g),p=x.side*(B[5*g+4]/100-x.entry_price);
 if(t<=x.exit_time)pts.push([(t-x.fill_time)/60,p,'inspect',t,utc(t)+' · '+fmt(p)])
 }
 pts.unshift([0,0,'inspect',x.fill_time,'Exécution']);pts.push([(x.exit_time-x.fill_time)/60,x.gross,'inspect',x.exit_time,'Liquidation · '+fmt(x.gross)]);
 return {name,c,pts}
}
function sameMinute(x,alt){
 const other=M.folds[F.year+'-'+(F.seed===42?137:42)];
 const z=[F,other].map(f=>{
 const r=f.joint.find(q=>q.decision_time===x.decision_time),[d,u]=f.th.consensus,ledger=f===F?T:alt;
 const trade=ledger.find(q=>q.name==='consensus'&&q.decision===x.decision);
 const before=ledger.find(q=>q.name==='consensus'&&q.decision<x.decision&&q.b>=x.decision);
 return [f.seed,r.down,d,r.up,u,sign(r.signal),trade?.id||(before?'Occupé · '+before.id:'Sans entrée')]
 });
 return card('Même minute dans les deux graines · '+utc(x.decision_time),table(['Graine ↗','Score ↓','Seuil ↓','Score ↑','Seuil ↑','Signal','Position'],z,j=>act('seedAt',F.year+'-'+z[j][0]+'|'+x.decision))+
 '<small>Scores double précision des journaux de décision. Cliquez une graine pour rejouer cette minute, même si elle ne mène à aucune entrée.</small>')
}
async function compare(){
 const candidates=T.filter(x=>x.name==='consensus'&&dir(x)),x=candidates.find(q=>q.id===S.compare)||candidates.find(q=>q.pair_id)||candidates[0];
 const rows=T.filter(z=>z.base_id===x.id&&z.name.startsWith('fixed_')),y=rows.find(z=>z.name===S.variant)||rows[0];
 const alt=await get('trades-'+F.year+'-'+(F.seed===42?137:42)),other=alt.filter(z=>z.name==='consensus'&&dir(z));
 const b=await bar('H4'),stop=Math.max(x.exit_time,y.exit_time),a=Math.max(0,upper(b,x.fill_time)-8),end=Math.min(b[b.length-5],stop+14400);
 const span=Math.ceil((stop-x.fill_time)/60);
 const plotTrade=z=>card(z.name+' · '+z.id,candles(b,'H4',end,90,tradeMarks(z),levels(z),'inspect',a,true)+tradeDetail(z));
 const pair=[...candidates,...other].filter(z=>S.group==='all'||S.group==='common'&&z.pair_id||S.group==='unique'&&!z.pair_id).sort((u,v)=>u.fill_time-v.fill_time);
 return title('Comparer les sorties','Consensus exclusivement · entrées et coûts identiques · comparaison rétrospective')+
 card('Même ouverture, une seule variation',row(sel('compare','Ancre',candidates.map(z=>[z.id,z.id+' · '+utc(z.fill_time)+' · '+sign(z.side)]),x.id),sel('variant','Sortie comparée',rows.map(z=>z.name),y.name),btn('Rejeu','trade',x.id))+
 graph([gainPath(x,span,ink,'Gelé'),{...gainPath(y,span,red,y.name),d:'6 3'}],{xmax:span,hi:17000,lo:-8100,limits:[16000,-8000],xname:'minutes depuis l’entrée'})+
 '<small>Brut aux clôtures échantillonnées et aux deux liquidations. Aucun prix après la sortie dans le gain latent. Les deux graphiques utilisent les mêmes H4.</small>'+
 records(rows,'name fill_time side entry_price exit_time exit_price reason gross net mfe mae given_back best_exec_net',j=>act('variant',rows[j].name)))+
 sameMinute(x,alt)+grid(plotTrade(x),plotTrade(y))+
 card('Entrées des deux graines',hint('Sur tout 2024, 17 entrées identiques donnent les mêmes 3 franchissements et 2 gains stricts. Les entrées propres donnent 11 puis 12 franchissements, 8 puis 3 gains. Sélectionner une ligne pour comparer sa sortie.')+
 row(sel('group','Appariement',[['all','Toutes'],['common','Communes'],['unique','Divergentes']],S.group))+
 table(['ID ↗','Date','Sens','Franchi','Net','Sortie','Correspondance'],pair.map(z=>[z.id,utc(z.fill_time),sign(z.side),z.crossed?'◆':'—',cash(z.net),z.reason,z.pair_id||'unique']),j=>act('anchor',pair[j].id))+
 records(M.seeds.filter(z=>z.year===F.year&&z.name==='consensus')))+sources()+how(A+'accounts/pairs.csv','accounts','pair_entries')
}
const cohort=()=>S.year?M.annual.filter(x=>x.year===S.year):M.alerts;
function alerts(){
 const data=M.triggers.filter(x=>x.year===S.year&&x.side===S.dir),eps=M.episodes.filter(x=>x.year===S.year&&x.side===S.dir);
 const candidate=cohort().filter(x=>dir(x)&&x.k===S.k);
 const x=candidate.filter(a=>({all:true,true:a.status===1,false:a.status===2||a.status===0,miss:a.large&&!a.timely,hold:!a.alert,refused:!a.executed,censored:a.status===-1&&a.executable})[S.kind]);
 const past=M.delaycases.filter(z=>z.source==='pivot_open'&&dir(z)&&(!S.year||z.year===S.year));
 const pts=[...new Set(past.map(z=>z.delay))].sort((a,b)=>a-b).map(d=>{const p=past.filter(z=>z.delay===d),n=cnt(p,z=>z.enough);return [d,n,'delay',d,d+' min · '+n+' / '+p.length]});
 return title('Du pivot à l’alerte','Analyse causale sur la grille M1 et comparaison au catalogue rétrospectif. Les bilans annuels sont bornés de nouveau.')+
 stats([['Grandes jambes · total',308,'catalog','legs'],['Accessibles à confirmation',112,'catalog','now'],['Groupes directionnels',195,'catalog','counts'],['Périodes disjointes',69,'catalog','groups'],['Après trois H4 · V2',69,'catalog','old']])+
 hint('Les 69 jambes rétrospectives après trois H4 couvrent 59 groupes de sens et 39 périodes. La variante observable attend des corps complets et peut être annulée par une alerte opposée.')+
 grid(card('Retard depuis le pivot connu après coup',graph([{name:'Reste > 16 000 sur '+fmt(past.length/8)+' jambes',pts,c:ink}],{xname:'minutes'})),
 card('Confirmations observables · succès / résolus',bars(data.map(z=>[z.k+' H4',z.precision,z.wins+' / '+z.resolved+' · '+pct(z.precision),'alertK',z.k]),1)+
 '<p class="sub">Cliquez une barre pour filtrer les mouvements. Les cas censurés sont hors de la précision.</p>'))+
 card('Précision et rappel · deux dénominateurs',records(data,'k triggers alerts executable resolved wins adverse expired ambiguous censored precision base lift_matched fp_week catalog detected recall episode_catalog episode_detected episode_recall trades refused median_delay max_recoil net_day max_drawdown',j=>act('alertK',data[j].k))+
 details('Épisodes d’alertes chevauchantes',records(eps))+
 row(sel('k','Corps H4',[0,1,2,3],S.k),sel('kind','Cas',[['all','Tout'],['true','Cible atteinte'],['false','Faux départ'],['hold','Attente annulée'],['miss','Jambe manquée'],['refused','Sans position'],['censored','Censure']],S.kind),fmt(x.length)+' lignes')+
 table(['Cas ↗','Jambe','Sens','Confirmation','Alerte','Prix','Étiquette','Blocage','À temps','Net réalisé'],x.map(a=>[a.id,a.movement_id,sign(a.side),utc(a.confirm_time),utc(a.decision_time),fmt(a.entry_price),a.executable?stateName(a.status):'—',a.rejection||'—',a.timely?'Oui':'—',cash(a.net)]),j=>act('alert',x[j].id)))+
 card('Quatre parcours H4 · analogues et échecs',hint('La capture originale n’a pas de dates certifiées. Les rapprochements utilisent des critères géométriques et temporels. Ce sont huit illustrations choisies dans toute la période.')+
 table(['Trajet ↗','Issue','UTC','Critère'],M.analogues.map(z=>[z.route.replace('-',' → '),z.result==='success'?'Cible':'Échec',utc(z.decision_time),esc(z.criterion)]),j=>act('analogue',M.analogues[j].id)))+how(A+'triggers/summary.csv','triggers','classify_period')+code('triggers','pulse')
}
async function showAlert(id,full=false){
 const src=full?M.alerts:cohort(),x=src.find(z=>z.id===id);
 if(!x)return modal('Alerte',na);
 const others=src.filter(z=>z.movement_id===x.movement_id).sort((a,b)=>a.k-b.k),original=others[0],variant=x.k?x:others[1]||x,b=await bar('H4'),analog=full?M.analogues.find(z=>z.movement_id===x.movement_id):null;
 const a=Math.max(0,upper(b,analog?.context_start_time||x.start_time)-4),end=Math.min(rawTime(B.length/5-1),Math.max(...others.map(z=>z.decision_time||0),x.end_time,x.confirm_time,original.label_end||0,variant.label_end||0)+14400);
 function sideChart(z){
 let marks=[[z.start_time,'P',ink],[z.confirm_time,'C',gold],[z.decision_time,'A',ink],[z.fill_time,'E',mint],[z.first_target,'◆',mint],[z.first_adverse,'×',red]];
 if(analog)marks.push([analog.context_start_time,'I',ink],[analog.middle_time,'II',gold]);
 return card('Après '+z.k+' H4 · '+(z.executable?stateName(z.status):z.rejection||'Annulation'),candles(b,'H4',end,90,marks,z.entry_price?levels(z):[],'inspect',a,true)+
 `<p>Décision ${utc(z.decision_time)} · entrée possible ${utc(z.fill_time)} à ${fmt(z.entry_price)}. Déjà parcouru ${fmt(z.consumed)}. Amplitude résiduelle vers l’extrême du catalogue ${fmt(z.remaining)}. Premier contact favorable ${utc(z.first_target)}. Adverse ${utc(z.first_adverse)}. Portefeuille · ${z.executed?'entrée retenue':z.rejection||'non exécutée'}.</p>`)
 }
 S.alert=x.id;
 modal('Jambe '+x.movement_id+' · '+sign(x.side),row(...others.map(z=>btn(z.k+' H4',full?'analogue':'alert',z.id,z.k===variant.k?'active':'')))+
 (analog?hint(esc(analog.criterion)+' Distance de sélection '+fmt(analog.distance,8)):'')+
 '<p>P pivot rétrospectif · C confirmation 8 000 · A alerte · E ouverture · ◆ cible · × adverse. Seule l’attente varie, ce qui peut déplacer ou annuler l’entrée. Les contacts incluent le suivi hypothétique.</p>'+
 grid(sideChart(original),sideChart(variant))+
 records(others,'id k confirm_time decision_time fill_time entry_price consumed remaining status executed rejection net isolated_net')+details('Valeurs exactes',pre({x,analog}))+proof(A+'triggers/'+(full||!S.year?'alerts':'annual_alerts')+'.csv'))
}
function families(){
 const f=M.families.filter(z=>fold(z)&&dir(z)),all=f.filter(z=>z.lift_pp!=null);
 return title('Familles apprises avant le test','160 fiches au total, regroupées par réseau, pli, graine et sens. Une famille peut partager des épisodes avec une autre.')+
 card('Écart de fréquence · points de pourcentage',graph([{name:'Écart à la base du sens',c:ink,pts:all.map((z,j)=>[j+1,z.lift_pp,'family',M.families.indexOf(z),z.method+' · '+z.family+' · '+z.side+' · '+fmt(z.lift_pp)])}],{dots:true,limits:[0],xname:'fiche'})+
 records(f,'method family side n_train n resolved wins censored episodes missed rate base lift_pp lift_pp_lo lift_pp_hi',j=>act('family',M.families.indexOf(f[j]))))+
 details('Stabilité entre entraînements archivés',records(M.stability))+how(R+'families/families.csv','neural','represent')
}
function family(n){
 const z=M.families[n];
 const show=(k,title)=>{const g=z[k];return card(title,g>=0&&g!=null?priceStrip(g)+row(utc(rawTime(g))+' · '+g,g>=F.start?btn('Rejouer la décision','minute',z.method+'|'+(g-F.start)):btn('Examiner','inspect',rawTime(g))):na)};
 modal(z.method+' · famille '+z.family+' · '+z.side,grid(show('prototype','Référence historique'),show('winner','Succès'))+grid(show('loser','Échec'),show('missed_example','Occasion manquée'))+details('Mesures et intervalles par blocs',pre(z)))
}
function legacy(){return M.legacy.find(z=>fold(z)&&z.name===S.name)}
function draws(){return M.draws.filter(z=>fold(z)&&z.name===S.name)}
function distribution(){
 const y=legacy();if(!y)return [];
 const xs=draws(),lo=Math.min(y.minimum,y.observed),w=(Math.max(y.maximum,y.observed)-lo)/12||1;
 return Array.from({length:12},(_,j)=>({a:lo+j*w,b:lo+(j+1)*w,data:xs.filter(z=>clamp(Math.floor((z.net_day-lo)/w),0,11)===j),marker:Math.min(11,Math.floor((y.observed-lo)/w))===j}))
}
function factors(){
 const y=legacy(),x=M.grid.filter(z=>fold(z)&&z.name===S.name),common=M.redundancy.filter(z=>fold(z)&&(z.left===S.name||z.right===S.name));
 return title('Le calendrier, le sens ou la sortie ?','8 192 simulations témoins V2 rejouées. Le protocole exploratoire V2.2 croise ensuite trois facteurs.')+
 (y?grid(card('Net par jour · '+y.draws+' tirages',bars(distribution().map((b,j)=>[fmt(b.a,0)+' à '+fmt(b.b,0),b.data.length,(b.marker?'◆ ':'')+b.data.length,'bin',j,b.marker?gold:ink]))+'<p class="sub">◆ classe contenant le résultat observé. Sélectionnez une classe pour ouvrir ses tirages.</p>'),
 card('Où se situe la règle ?',stats([['Observé / jour',cash(y.observed)],['Rang sur '+(y.draws+1),y.rank],['Tirages positifs',pct(y.positive)],['Au moins aussi bons',pct(y.above)],['Centile',pct(y.percentile)],['Exposition',pct(y.exposure)],['Moyenne',fmt(y.mean)],['Q05 · Q50 · Q95',[y.p05,y.p50,y.p95].map(v=>fmt(v,0)).join(' · ')],['Écart à ±1 pt',fmt(y.matched_gap)]])+details('Influence des extrêmes et asymétrie',pre(y)))):hint('Tirages non disponibles pour cette graine et cette règle. Les règles déterministes n’ont été simulées qu’une fois par année.'))+
 card('Huit combinaisons par mode',hint('Les directions aléatoires sont équiprobables. Horaires témoins appariés selon le mois et la tranche UTC. La sortie fixe à 1 440 minutes sans stop est propre à cette expérience. Les trajectoires isolées se chevauchent. La colonne net_day ne représente alors pas un portefeuille.')+
 (x.length?records(x,'mode timing direction exit identified reason reps alerts trades blocked minutes exposure up_share net_day without_best without_worst',j=>act('cell',M.grid.indexOf(x[j]))):'Grille disponible pour la cassure en graine 42 et le consensus dans les deux graines.')+
 details('Effets et incertitude sur 28 et 56 jours',records(M.contrasts.filter(z=>z.source==='factors'&&fold(z)&&z.name===S.name),'mode factor block effect lo hi p holm_family global_holm')))+
 card('Onze scénarios positifs sur les quatre essais',records(M.positive.filter(fold),'name trades exposure net_per_day',j=>act('scenario',M.positive.filter(fold)[j].name))+
 details('Redondance des dates, sens et positions',records(common)))+
 how(A+'factors/legacy.csv','factors','legacy_job')+how(A+'factors/grid.csv','factors','attribution')
}
async function trial(type,id,j){
 const z=type==='draw'?legacy():M.grid[id],k=[type,z.year,z.seed,z.name,...(type==='draw'?[]:[z.timing,z.direction,z.exit])].join('-');
 const x=(await get(k)).filter(v=>v.draw===j);
 modal('Simulation '+k+' · tirage '+j,records(x,'trade decision_time side fill_time entry_cents exit_time exit_cents reason net',l=>act('inspect',x[l].decision_time))+proof(A+'factors/'+type+'_trades.parquet','Prix en centièmes, net en unités de prix.'))
}
function cell(id){
 const z=M.grid[id],xs=M.cells.filter(v=>['year','seed','name','mode','timing','direction','exit'].every(k=>z[k]===v[k]));
 modal('Grille · '+z.mode,(z.mode==='isolated'?hint('Trajectoires isolées agrégées par tirage. Détail minute individuel non archivé.'):z.identified?'':hint('Sens hors alerte non identifiable.'))+records(xs,'draw alerts trades minutes exposure up_trades net_day without_best without_worst',z.mode==='portfolio'?j=>act('trial',id+'|'+xs[j].draw):null)+pre(z))
}
function calibration(){
 const d=S.dir||-1,s=side(d),method=S.name,filter=z=>fold(z)&&z.method===method&&z.side===s;
 const cal=M.calibration.filter(filter),pr=M.curves.filter(filter),v=M.perf.find(filter),st=M.calAudit.stages.filter(z=>z.side===s&&z.year===F.year);
 const kept=M.calAudit.stages.filter(z=>z.side==='down'&&z.stage==='keep');
 return title('De la calibration au test','Le bloc de calibration précède l’année indiquée. Les fenêtres se chevauchent. Un succès par minute peut appartenir au même épisode.')+
 card('Deux blocs baissiers antérieurs · référence',bars(kept.map(z=>[z.year,z.rate,z.positives+' / '+z.resolved+' · '+z.groups+' groupes','keep',z.year]),1)+
 records(kept,'year start end resolved positives rate groups price_p50 vol_p50',j=>act('keep',kept[j].year)))+
 grid(card('Fiabilité · '+s,graph([{name:'Fréquence constatée',c:ink,pts:cal.map(z=>[z.mean,z.rate,'calbin',Math.round(z.lower*10),'n='+z.n+' · '+pct(z.rate)])}],{diag:true,hi:1,xmax:1,xname:'score moyen'})+
 (v?hint('Base '+pct(v.base)+' · '+fmt(v.positives)+' / '+fmt(v.resolved)+' · '+v.episodes+' groupes. Brier '+fmt(v.brier,6)):'')+
 records(cal,'lower n mean rate',j=>act('calbin',Math.round(cal[j].lower*10)))),
 card('Précision selon le seuil',graph([{name:'Précision historique',c:mint,pts:pr.map(z=>[z.threshold,z.precision,'cut',z.threshold,'≥ '+z.threshold+' · rappel '+pct(z.recall)])}],{hi:1,xmax:1,xname:'seuil de diagnostic'})+
 '<p>Les courbes test utilisent les fichiers float32. La précision par seuil inclut l’égalité. Le signal du portefeuille exige le dépassement strict en double précision.</p>'))+
 card('Du bloc complet aux observations retenues',records(st,'stage start end n available censored censored_gap censored_cut ambiguous resolved positives rate groups largest price_p50 vol_p50',j=>act('stage',M.calAudit.stages.indexOf(st[j])))+
 details('Transformation par modèle',records(M.calAudit.transform.filter(z=>fold(z)&&z.side===s)))+
 details('Évolution mensuelle dans le test',records(M.drift.filter(filter))))+
 how(R+'evaluation/calibration.csv','analysis','curves')+code('scoring','calibrate')
}
function models(){
 const x=M.perf.filter(z=>fold(z)&&dir(z)),v=M.books.filter(z=>fold(z)&&z.side===S.dir);
 const y=x.map(z=>[z.method,z.side,F.members.includes(z.method)?'◆':'—',F.sources[z.method]?'brut':F.th[z.method]?'agrégé':'règle',fmt(z.resolved),fmt(z.alerts),fmt(z.tp),fmt(z.fp),pct(z.precision),pct(z.episode_recall),fmt(z.brier,6),fmt(z.pr_auc_ap,6)]);
 return title('Couverture des modèles','46 séries de signaux et 105 scénarios par pli. Les décisions à la minute, les épisodes distincts et les portefeuilles ont des dénominateurs différents.')+
 card('Méthodes · ouvrir les alertes du sens choisi',table(['Méthode ↗','Sens','Consensus','Type','Résolus','Alertes','Vrais','Faux','Précision','Rappel épisodes','Brier','AP'],y,j=>act('method',x[j].method+'|'+x[j].side))+
 details('Historique des neuf réseaux archivés',pre(F.hist))+
 details('Choix de la sortie et politiques par renforcement',pre({simple:F.simple,politiques:F.rl})+code('portfolio_rl','actions')))+
 card('Résultats économiques · sélectionner un journal',records(v,'name trades gross cost net net_per_day crossed realized break_even exposure',j=>act('scenario',v[j].name))+
 hint('Les comparaisons corrigées figurent sous Robustesse. La présence de code ou de poids ne prouve pas l’utilisation d’une variante.'))+
 how(R+'evaluation/classification.csv','analysis','scores')+sources()
}
function risk(){
 const x=chosen(),n=F.year===2024?366:365,a=Date.UTC(F.year,0,1)/1000;
 const days=Array.from({length:n},()=>[]);for(const z of x)days[clamp(Math.floor((z.exit_time-1-a)/86400),0,n-1)].push(z);
 let v=0,g=0,high=0;
 const y=days.map((z,i)=>{v+=sum(z,'net');g+=sum(z,'gross');high=Math.max(high,v);return [i+1,g,v,v-high]});
 const ser=(k,name,c,d='')=>({name,c,d,pts:y.map(r=>[r[0],r[k],'day',r[0]-1,utc(a+(r[0]-1)*86400).slice(0,10)+' · '+fmt(r[k])])});
 const empty=days.filter(z=>!z.length).length,flat=days.filter((z,i)=>!x.some(t=>t.fill_time<a+(i+1)*86400&&t.exit_time>=a+i*86400)).length;
 return title('Risque du portefeuille','Cumul réalisé à la date UTC de la seconde précédant la liquidation. Sélectionnez un jour pour examiner les transactions.')+
 stats([['Jours sans clôture',empty],['Jours sans position',flat],['Repli maximal',fmt(-Math.min(...y.map(z=>z[3])))],['Coût d’équilibre',fmt(x.length?g/x.length:null)]])+
 grid(card('Cumul brut et net',graph([ser(1,'Brut',ink),ser(2,'Net',mint,'6 3')],{xname:'jour UTC'})),card('Sous le dernier sommet',graph([ser(3,'Repli du net',red)],{xname:'jour UTC'})))+
 card('Stress à transactions constantes',table(['Frais','Net','Net / jour'],[0,50,100,200].map(fee=>[fee,cash(g-fee*x.length),cash((g-fee*x.length)/n)]))+'<p>Le coût d’équilibre est le brut par transaction. Une valeur négative indique une perte avant frais.</p>')+sources()
}
function control(){
 const x=M.numeric.filter(fold),y=M.paired.filter(fold),r=M.review.rounding?.filter(fold)||[],a=M.contrasts;
 return title('Robustesse et précision numérique','Une comparaison des sorties brutes sur des requêtes ciblées a une portée différente du contrôle des signaux finaux sur le pli entier.')+
 card('CPU / GPU · tests V2 archivés',records(x,'method queries near cpu_gpu_delta cpu_changes fp32_changes bf16_changes cpu_near_calibrated cpu_changes_calibrated cpu_exact_alert_changes alternative_alert_changes',j=>act('numeric',M.numeric.indexOf(x[j])))+
 proof('artifacts/v2_16000/neural_tests/research/parity.csv')+code('neural','_precision'))+
 card('Double précision et arrondis de stockage',records(M.review.parity?.filter(fold),'method rows double_active threshold_ties float32_changed rounded_both_changed float32_filled delta')+
 details('Exemples de bascule · ouvrir la décision',records(r,'method decision_time down up rounded_down rounded_up signal rounded_signal filled',j=>act('minute',r[j].method+'|'+r[j].i)))+
 proof(A+'review/parity.csv'))+
 card('Famille V2 · 978 comparaisons calculables',hint('20 écarts relatifs après Holm. Les stratégies concernées ont toutes un solde négatif. Les lignes identiquement nulles restent hors famille.')+
 records(y,'name reference block mean lo hi p holm',j=>act('scenario',y[j].name))+
 details('Les 20 écarts dans les quatre plis',records(M.paired.filter(z=>z.holm!=null&&z.holm<=.05))))+
 card('Diagnostics V2.2 · correction séparée',hint('Blocs calendaires de 28 et 56 jours. 20 000 tirages. Intervalles ponctuels à 95 %. Holm par famille et sur '+cnt(a,z=>z.p!=null)+' contrastes calculables. Les confirmations mesurent un écart de fréquence, les autres un écart net quotidien.')+
 records(a.filter(z=>fold(z)||z.source==='triggers'&&[0,F.year].includes(z.year)),'source year seed name mode factor k side reference block effect lo hi p holm_family global_holm'))+
 how(A+'contrasts.csv','links','holm')+code('analysis','paired')
}
