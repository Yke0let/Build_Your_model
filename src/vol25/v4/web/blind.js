function fresh(){
 pause();cache.clear();incoming.clear();
 const seen=readLocal('seen-'+S.run,[]),pool=Array.from({length:cfg.total},(_,j)=>j).filter(j=>!seen.includes(j));
 let choice=crypto.getRandomValues(new Uint32Array(1))[0]/4294967296;
 S.idx=pool.length?pool[Math.floor(choice*pool.length)]:Math.floor(choice*cfg.total);
 S.redo=!pool.length;
 saveLocal('seen-'+S.run,unique([...seen,S.idx]));
 Object.assign(S,{page:'blind',step:0,revealed:false,session:crypto.randomUUID(),offset:0,caseT:0,current:0,note:'',ended:false});
}
function advance(){
 if(!S.caseT||$('body').hasAttribute('aria-busy'))return false;
 if(S.step<cfg.steps&&!S.ended&&!S.revealed){S.step++;S.offset=0;return true}
 pause();return false
}
async function content(){
 $('global').innerHTML=runSelect()+'<a href="index.html" class="button">Retour à l’Atlas</a>';
 $('nav').innerHTML='';
 const epoch=S.session,step=S.step;
 const q=await get(`b-${S.run}-${S.idx}-${S.step}`,'blind');
 if(epoch!==S.session||step!==S.step)return "";
 if(!S.caseT)S.caseT=q.t-step*14400;
 S.ended=!q.bars.H4;S.current=q.t;
 if(S.step===cfg.steps||S.ended||S.revealed)pause();
 const show=u=>candles(windowBars(q.bars[u]||[]),u,{narrow:u!==S.unit})+ohlcPart(q.forming[u],q.t);
 const intro=title('Rejeu autonome · '+(S.revealed?'suite révélée':'futur masqué'),utc(q.t)+' UTC',
   'Sélection aléatoire sur la grille admissible. Chaque pas découvre quatre heures. Toutes les vues s’arrêtent au même instant.');
 const controls=row(btn('Autre tirage','fresh'),...(!S.revealed&&S.step<cfg.steps&&!S.ended?
    [btn(S.playing?'Ⅱ Pause':'▷ Lecture','play'),btn('Pas suivant →','next')]:[]),
    S.revealed?tag('Révélé'):btn('Révéler la suite','reveal','','go'),tag(S.step+' / '+cfg.steps+' pas'));
 const status=S.redo?hint('Tous les tirages ont déjà été présentés. La nouvelle fenêtre est une révision.',true):'';
 let html=intro+card('',controls+status+zoom(false)+
   (S.ended?hint('Continuité interrompue. Aucun saut au-delà du trou.',true):show(S.unit)))+
   grid(card(sel('lower','Unité fine',cfg.units),show(S.lower)),card(sel('upper','Contexte',cfg.units),show(S.upper)))+
   card('Votre lecture',form()+hint('Les notes mémorisent le pas et l’état de révélation au moment où vous écrivez. Raccourcis clavier · flèche droite pour avancer, espace pour lire ou suspendre.'));
 if(S.revealed){
  const z=unpack(await get('labels-'+S.run,'grid')).filter(x=>x.t===S.caseT);
  const pilot=unpack((await get('cases-'+S.run+'-pilot')).observations);
  html+=card('Depuis la décision initiale · '+utc(S.caseT),hint('Vues rétrospectives après révélation. Seuil strict de 16 000, adverse de 8 000. Les deux sens peuvent réussir.')+btn(S.stop?'Masquer le recul':'Recul de 8 000','stop')+
   grid(...await Promise.all(z.map(async x=>{
    const pred=pilot.find(p=>p.t===x.t&&p.side===x.side);
    return card(pdir(x.side),hint(fam(pred?.family)+' · P augmentée '+pct(pred?.p)+' · contexte '+pct(pred?.p_ctx))+await future(x)+details('Autres horizons',await horizon(x)))
   })))+source('events/labels.parquet, scores/horizons.parquet · t '+S.caseT));
 }
 return html;
}
function command(cmd){
 if(cmd==='fresh')fresh();
 else if(cmd==='next'){pause();advance()}
 else if(cmd==='play')S.playing=!S.playing;
 else if(cmd==='reveal'){pause();S.revealed=true}
 else return false;
 return true;
}
function change(id){if(id==='run')fresh()}
fresh();
