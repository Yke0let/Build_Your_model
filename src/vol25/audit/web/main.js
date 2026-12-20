const views={journal,replay,compare,alerts,families,factors,models,cal:calibration,risk,control};
const directions=[[0,'Les deux'],[-1,'Vente'],[1,'Achat']];
function filters(){
 if(S.page==='replay')return '';
 if(['journal','risk'].includes(S.page))return dlFilters();
 const key=sel('key','Année · graine',Object.keys(M.folds),S.key);
 let body=key;
 if(S.page==='alerts')body=sel('year','Période',[[0,'2020–2024'],2020,2021,2022,2023,2024],S.year);
 if(['models','families','alerts','compare'].includes(S.page))body+=sel('dir','Sens',directions,S.dir);
 if(S.page==='cal')body+=sel('dir','Sens',directions.slice(1),S.dir)+sel('name','Méthode',Object.keys(F.th),S.name);
 if(S.page==='factors')body+=sel('name','Scénario',M.legacy.filter(fold).map(z=>z.name),S.name);
 return '<div class="row">'+body+'</div>'
}
function resetForPage(){
 if(S.page==='compare'){S.name='consensus';if(!T.some(t=>t.id===S.compare&&t.name==='consensus'&&dir(t)))S.compare=(subset().find(t=>t.pair_id)||subset()[0])?.id;if(!['common','unique','all'].includes(S.group))S.group='all'}
 if(S.page==='cal'){if(!F.th[S.name])S.name='consensus';if(!S.dir)S.dir=-1}
 if(S.page==='factors'&&!legacy())S.name='consensus';
}
function fail(e){stop();$('work').textContent='Erreur de lecture · '+e.message;console.error(e)}
async function render(){
 const n=++token;
 $('work').textContent='Lecture…';
 try{
 if(!F||F.key!==S.key)await loadFold();
 resetForPage();
 const body=await views[S.page]();if(n!==token)return;
 $('nav').innerHTML=Object.entries(pages).map(([k,l])=>btn(l,'page',k,S.page===k?'active':'')).join('');
 $('filters').innerHTML=filters();$('app').innerHTML=body;$('work').textContent='';
 const item=$('nav').querySelector('.active');
 if(item)$('nav').scrollLeft=Math.max(0,item.offsetLeft-0.4*$('nav').offsetWidth);
 }catch(e){if(n===token)fail(e)}
}
function hideModal(){if($('dialog').open)$('dialog').close();$('dialog').replaceChildren()}
async function openCase(key,name,i){
 stop();hideModal();if(S.page!=='replay')prev={state:{...S},scroll:scrollY};
 Object.assign(S,{key,name,i,focus:i,blind:true,page:'replay',node:5,show:false,remove:'',rev:false,alert:''});
 if(F.key!==key)await loadFold();
 S.way=signal(i)||S.dir||-1;S.model=F.raw.includes(name)?name:'siamese';
 await render();scrollTo(0,0)
}
async function openTrade(id){
 const key=id.split('-').slice(0,2).join('-'),z=(await get('trades-'+key)).find(t=>t.id===id);
 await openCase(key,z.name,z.decision)
}
async function navigate(page){
 stop();hideModal();
 if(page==='replay'&&S.page!=='replay'){
 if(S.page==='alerts'||S.page==='families')return openCase(S.key,'consensus',clamp(S.focus,0,F.n-1));
 const z=chosen()[0];return openCase(S.key,S.name,z?.decision??0)
 }
 S.page=page;await render();scrollTo(0,0)
}
function priceInspect(t){
 const g=upper(B,t);
 if(g<0)return;
 const can=F.start<=g&&g<F.start+F.n&&S.page!=='replay';
 modal('M1 n° '+g+' · '+utc(rawTime(g))+' UTC',priceStrip(g)+table(['Ouverture UTC','O','H','B','C'],[[utc(rawTime(g)-60),...Array.from(B.slice(g*5+1,g*5+5),v=>fmt(v/100))]])+
 (can?btn('Ouvrir dans le rejeu · '+S.name,'minute',S.name+'|'+(g-F.start)):'')+proof(R+'bars.parquet'))
}
async function action(o,v,element){
 const n=+v,parts=v.split('|');let node=false;
 if(o!=='play'&&o!=='copy')stop();
 switch(o){
 case 'page':return navigate(v);
 case 'notes':return notebook();
 case 'dismiss':return $('notebook').close();
 case 'copyNotes':await copy(formatNotes('md'));$('feedback').textContent='Copié.';return;
 case 'download':return download(v);
 case 'copy':await copy(v);element.textContent='Copié';return;
 case 'close':return hideModal();
 case 'clear':Object.assign(S,{dir:0,group:'all',offset:0});break;
 case 'ledger':S.offset=n;break;
 case 'fold':S.key=v;S.group='all';S.offset=0;return navigate('journal');
 case 'trade':return openTrade(v);
 case 'demo':return openCase('2024-42','consensus',60);
 case 'minute':return openCase(S.key,parts[0],+parts[1]);
 case 'matrix':return modal('Transactions de la cellule',tradeTable(chosen().filter(z=>+z.crossed===+parts[0]&&+z.realized===+parts[1])));
 case 'scan':return scan(v);
 case 'scanpage':return listScan(n);
 case 'method':return scan('signaled',parts[0],parts[1]==='down'?-1:1);
 case 'back':if(!prev)return navigate('journal');Object.assign(S,prev.state);await render();scrollTo(0,prev.scroll);prev=null;return;
 case 'reveal':S.blind=!S.blind;S.rev=true;S.show=false;if(S.blind)S.i=S.focus;break;
 case 'start':S.i=0;break;
 case 'step':move(stamp(S.i)+S.step*n*60);break;
 case 'play':return play();
 case 'quick':S.sub=v;break;
 case 'zoom':S.zoom=clamp(Math.round(S.zoom*n),12,300);break;
 case 'pin':S.focus=S.i;S.blind=true;break;
 case 'jump':S.i=S.focus;break;
 case 'exit':if(!S.blind&&focusTrade())move(focusTrade().exit_time);break;
 case 'candle':if(!S.blind||n<=stamp(S.i)){const j=upper(B,n)-F.start;if(j<0)return priceInspect(n);S.i=clamp(j,0,F.n-1)}break;
 case 'inspect':return priceInspect(n);
 case 'node':S.node=n;node=true;break;
 case 'model':S.model=v;S.node=4;node=true;break;
 case 'future':S.show=!S.show;node=true;break;
 case 'neighbor':S.metric=parts[0];S.neighbor=+parts[1];node=true;break;
 case 'horizon':{
 const m=S.hazard||'hazard',z=await aux(S.i),a=48+21*['hazard','knn','kit_pair'].indexOf(m)+3*[240,720,1440,4320,10080,20160,40320].indexOf(n);
 return modal(m+' · '+n+' minutes',(Number.isFinite(z[a])?pre({i:F.start+S.i,cible:z[a],adverse:z[a+1],survie:z[a+2]}):hint('Incidence non disponible à cet horizon.'))+(S.blind?hint('Bilan de cohorte masqué.'):records(M.inc.filter(r=>+r.year===F.year&&r.side===side(S.way)&&r.horizon===n)))+code('analysis','risk_table'))}
 case 'comparison':S.compare=focusTrade()?.base_id||'';S.dir=0;return navigate('compare');
 case 'seedAt':return openCase(parts[0],'consensus',+parts[1]);
 case 'anchor':S.key=parts[0].split('-').slice(0,2).join('-');S.compare=v;return navigate('compare');
 case 'variant':S.variant=v;break;
 case 'scenario':S.name=v;S.group='all';S.offset=0;return navigate('journal');
 case 'alertK':S.k=n;S.kind='all';break;
 case 'alert':return showAlert(v);
 case 'analogue':return showAlert(v,true);
 case 'catalog':{
 if(v==='legs')return modal('308 jambes · catalogue V2',records(M.legs,'movement_id side start_time end_time confirm_time amplitude',j=>act('inspect',M.legs[j].confirm_time)));
 if(v==='counts'||v==='groups'){
 const x=v==='counts'?M.counts:[...new Set(M.counts.map(z=>z.cluster))].map(c=>{let list=M.counts.filter(z=>z.cluster===c);return {cluster:c,first:Math.min(...list.map(z=>z.first)),last:Math.max(...list.map(z=>z.last)),groupes:list.length}});
 return modal('Groupes de réussite',records(x,null,j=>act('inspect',x[j].first)))}
 const x=M.oldAlerts.filter(z=>z.k===(v==='now'?0:3)&&z.enough);
 return modal('Reste strict · catalogue rétrospectif',records(x,'movement_id side entry_time entry_price remaining episode cluster',j=>act('inspect',x[j].entry_time)))}
 case 'delay':{
 const x=M.delaycases.filter(z=>z.source==='pivot_open'&&z.delay===n&&dir(z)&&(!S.year||S.year===z.year));return modal('Retard '+n+' minutes',records(x,'movement_id side entry_time entry_price status remaining',j=>act('inspect',x[j].entry_time||M.legs.find(l=>l.movement_id===x[j].movement_id)?.start_time)))}
 case 'family':return family(n);
 case 'bin':{const x=distribution()[n].data;return modal('Tirages · '+S.key+' · '+S.name,records(x,'draw trades net_day exposure up_trades minutes without_best without_worst',j=>act('draw',x[j].draw)))}
 case 'draw':return trial('draw',0,n);
 case 'cell':return cell(n);
 case 'trial':return trial('factor',+parts[0],+parts[1]);
 case 'calbin':return scan('bin',S.name,S.dir,n);
 case 'cut':return scan('threshold',S.name,S.dir,-1,n);
 case 'keep':{const x=M.calAudit.keep.filter(z=>z.year===n&&z.side==='down');return modal('Calibration baissière · '+n,records(x,null,j=>act('inspect',x[j].decision_time)))}
 case 'stage':{
 const z=M.calAudit.stages[n];
 const xs=M.calAudit.keep.filter(x=>x.year===z.year&&x.side===z.side);
 return modal('Bloc '+z.stage,pre(z)+(z.stage==='keep'?records(xs,null,j=>act('inspect',xs[j].decision_time)):records(M.calAudit.episodes.filter(x=>x.year===z.year&&x.side===z.side&&x.stage===z.stage))))
 }
 case 'numeric':return modal('Parité ciblée',pre(M.numeric[n])+code('neural','_precision'));
 case 'day':{
 const t=Date.UTC(F.year,0,1)/1000+n*86400,x=chosen().filter(z=>z.exit_time>t&&z.exit_time<=t+86400);
 return modal(utc(t).slice(0,10)+' · liquidations',tradeTable(x)+btn('Ouvrir le début de journée','inspect',t))}
 default:return
 }
 const scroll=scrollY;await render();if(node)$('details')?.scrollIntoView();else scrollTo(0,scroll)
}
document.addEventListener('click',e=>{const b=e.target.closest('[data-do]');if(b&&b.dataset.do==='trade'&&b.closest('svg')&&e.detail){
 const close=[...b.closest('svg').querySelectorAll('[data-do="trade"]')].filter(a=>{
 const box=a.getBoundingClientRect();return Math.hypot(box.x+box.width/2-e.clientX,box.y+box.height/2-e.clientY)<6});
 if(close.length>1)return modal('Points voisins · choisir un identifiant',tradeTable(close.map(a=>T.find(t=>t.id===a.dataset.v))))
 }
 if(b)action(b.dataset.do,b.dataset.v||'',b).catch(fail)});
document.addEventListener('input',e=>{if(e.target.id==='feature')for(const r of $('variables').querySelectorAll('tbody tr'))r.hidden=!r.textContent.toLowerCase().includes(e.target.value.toLowerCase())});
document.addEventListener('change',async e=>{
 const {id,value}=e.target;if(id!=='time'&&e.target.tagName!=='SELECT')return;
 stop();let pos=scrollY;
 if(id==='time'){if(!value)return;move(Date.parse(value+'Z')/1000)}
 else{S[id]=['k','way','speed','step','dir','year'].includes(id)?+value:value;if(['key','name','dir','group'].includes(id))S.offset=0;if(id==='metric')S.neighbor=0}
 await render();scrollTo(0,pos)
});
document.addEventListener('keydown',e=>{
 if(e.key==='Enter'&&e.target.matches('tr[data-do],g[data-do]')){e.preventDefault();e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}));return}
 if(S.page!=='replay'||$('dialog').open||$('notebook').open||['INPUT','SELECT','TEXTAREA'].includes(e.target.tagName))return;
 let a={ArrowLeft:['step','-1'],ArrowRight:['step','1'],' ':['play',''],d:['jump',''],Home:['start','']}[e.key];
 if(a){e.preventDefault();action(...a).catch(fail)}
});
(async()=>{[M,B]=await Promise.all([get('meta'),bar('M1')]);units=Object.keys(M.layout.lengths);await render()})().catch(fail);
