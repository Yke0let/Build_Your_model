async function draw(reset=false){
 const seq=++serial;clearTimeout(timer);
 const old=document.activeElement?.id;
 $('body').setAttribute('aria-busy','true');
 try{
  const h=await content();
  if(seq!==serial)return;
  $('body').innerHTML=h;
  if(reset)window.scrollTo(0,0);
  else if(old&&$(old)&&old!=='body')$(old).focus({preventScroll:true});
  if(S.playing)timer=setTimeout(()=>{remember();if(S.playing&&advance())draw()},1550)
 }catch(e){
  if(seq!==serial)return;
  pause();$('body').innerHTML=card('Lecture interrompue',hint(esc(e.message),true)+hint('Vérifiez la présence du dossier assets à côté de cette page et utilisez un navigateur récent. La consultation ne demande aucune connexion externe.')+btn('Réessayer','retry'));
 }finally{if(seq===serial)$('body').removeAttribute('aria-busy')}
}
document.addEventListener('change',e=>{
 if($('body').hasAttribute('aria-busy')){e.preventDefault();return}
 const el=e.target;if(el.tagName!=='SELECT')return;
 remember();const id=el.id;
 S[id]=typeof S[id]==='number'?Number(el.value):el.value;
 if(['unit','depth'].includes(id))S.offset=0;
 change(id);draw();
});
document.addEventListener('click',e=>{
 if($('body').hasAttribute('aria-busy')){e.preventDefault();return}
 const a=e.target.closest('[data-do]');if(!a)return;
 const {do:cmd,v}=a.dataset;remember();
 if(cmd==='save'){record();return}
 if(cmd==='export'){exportNotes(v);return}
 if(cmd==='close'){$('drawer').close();return}
 if(cmd==='candle'){modal('Bougie clôturée',hint(esc(v))+source('scales/bars_{unité}.npy · scales.native, OHLC en centièmes'));return}
 if(cmd==='zoom'){
  let m=[5,10,20,50,100,200];S.depth=m[clamp(m.indexOf(S.depth)+Number(v),0,5)];S.offset=0
 }else if(cmd==='pan')S.offset=v==='0'?0:clamp(S.offset+Number(v)*Math.ceil(S.depth/2),0,200-S.depth);
 else if(cmd==='stop')S.stop=!S.stop;
 else if(cmd==='retry'){cache.clear()}
 else if(!command(cmd,v))return;
 draw(['page','family','one','mov','fresh','back','example','inspect'].includes(cmd));
});
document.addEventListener('keydown',e=>{
 if($('body').hasAttribute('aria-busy')){e.preventDefault();return}
 if(/INPUT|TEXTAREA|SELECT/.test(e.target.tagName)||$('drawer').open)return;
 if((e.key==='Enter'||e.key===' ')&&e.target.matches('[data-do]:not(button)')){e.preventDefault();e.target.dispatchEvent(new MouseEvent('click',{bubbles:true}));return}
 if(e.target.matches('g[data-do]')&&['ArrowLeft','ArrowRight'].includes(e.key)){
  e.preventDefault();let n=e.key==='ArrowRight'?e.target.nextElementSibling:e.target.previousElementSibling;
  if(n?.matches('g[data-do]')){e.target.tabIndex=-1;n.tabIndex=0;n.focus()}return
 }
 if(cfg.blind&&!S.revealed&&!e.target.matches('button,a')&&['ArrowRight',' '].includes(e.key)){
  e.preventDefault();remember();command(e.key===' '?'play':'next');draw()
 }
});
draw();
