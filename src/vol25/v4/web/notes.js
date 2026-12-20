// Stockage autonome adapté de V3 web/notebook.js, export protégé de V2.2 web/notes.js.
const storage='vol25.local.atlas.v4.',memory={};
let persistent=true;
function readLocal(k,d){try{return JSON.parse(localStorage.getItem(storage+k)||'null')??d}catch{persistent=false;return memory[k]??d}}
function saveLocal(k,v){memory[k]=v;try{localStorage.setItem(storage+k,JSON.stringify(v))}catch{persistent=false}}
function form(){
 return `<label for="idea">Mon hypothèse ou ma décision</label><textarea id="idea" maxlength="3000" placeholder="Quelles bougies justifient votre lecture ?">${esc(S.note)}</textarea>`+
  row(btn('Enregistrer','save','','go'),btn('Exporter JSON','export','json'),btn('Exporter CSV','export','csv'))+
  hint('Stockage local à ce document. Les notes restent indépendantes de tous les modèles.'+(!persistent?' Stockage bloqué, exportez avant de fermer.':''),!persistent)
}
function record(){
 remember();if(!S.note.trim()){notify('Saisissez votre observation.');return}
 const all=readLocal('notes',[]);
 all.push({date:new Date().toISOString(),session:S.session||'',mode:cfg.blind?'aveugle':S.page,perimetre:S.run,
    methode:cfg.blind?'':S.method,direction:S.side,famille:S.family,t:S.caseT,instant:utc(S.current||S.caseT),
    unite:S.unit,profondeur:S.depth,decalage:S.offset,pas:S.step,revele:cfg.blind?S.revealed:true,
    suiteA:S.revealA,suiteB:S.revealB,hypothese:S.note});
 saveLocal('notes',all);S.note='';if($('idea'))$('idea').value='';
 notify(persistent?'Note enregistrée.':'Mémoire temporaire uniquement. Exportez avant de fermer.');
 if(!cfg.blind&&S.page==='book')draw()
}
function exportNotes(kind){
 const a=readLocal('notes',[]);
 if(!a.length){notify('Le carnet est vide.');return}
 const quote=v=>'"'+String(v??'').replace(/^\s*[=+@-]/,"'$&").replaceAll('"','""')+'"';
 const raw=kind==='json'?JSON.stringify(a,null,2):'\uFEFF'+[Object.keys(a[0]),...a.map(Object.values)].map(r=>r.map(quote).join(',')).join('\r\n');
 download('atlas-v4-'+(cfg.blind?'aveugle':'exploration')+'.'+kind,raw)
}
