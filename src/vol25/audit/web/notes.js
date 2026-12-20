const storageKey="v25.atelier.v22.notes";
let notes=[],storageOK=true;
try{const xs=JSON.parse(localStorage.getItem(storageKey)||'[]');if(!Array.isArray(xs))throw Error();notes=xs}catch{storageOK=false}
async function copy(text){
 try{await navigator.clipboard.writeText(text)}
 catch{
 const e=document.createElement('textarea');($('notebook').open?$('notebook'):$('dialog').open?$('dialog'):document.body).appendChild(e);e.value=text;e.select();document.execCommand('copy');e.remove()
 }
}
function formatNotes(type){
 if(type==='json')return JSON.stringify(notes,null,2);
 if(type==='md')return '# Carnet Volatility 25\n\n'+notes.map(z=>'## '+z.date+' · '+z.cas+'\n\n'+Object.entries(z).map(([k,v])=>'- **'+k+'** '+String(v).replaceAll('<','&lt;')).join('\n')+'\n').join('\n');
 const q=v=>'"'+String(v).replace(/^[\s]*[=+@-]/,"'$&").replaceAll('"','""')+'"';
 return '\uFEFF'+[Object.keys(notes[0]||{}),...notes.map(Object.values)].map(r=>r.map(q).join(',')).join('\r\n')
}
function download(type){
 const url=URL.createObjectURL(new Blob([formatNotes(type)],{type:'text/plain;charset=utf-8'})),a=document.createElement('a');
 a.href=url;a.download='observations-v25.'+type;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),5000)
}
function noteContext(){
 const blind=S.page==='replay'&&S.blind,t=S.page==='replay'?stamp(S.i):0;
 const id=S.page==='replay'?S.key+'-D'+(F.start+S.focus):S.page==='alerts'?S.alert:S.page==='compare'?S.compare:S.name;
 return {version:M.version,protocole:M.protocol,vue:pages[S.page],cas:id||S.key,transaction:S.page==='replay'&&!blind?focusTrade()?.id||'—':'—',cloture:utc(t),masque:blind,apres_revelation:!blind||S.rev,contexte:$('dialog').open?$('dialog').querySelector('h2')?.textContent||'':'',parametres:JSON.stringify(S)}
}
function notebook(){
 stop();const e=$('notebook'),z=noteContext();
 e.innerHTML=`<div class="row top"><h2>Mon carnet · ${notes.length}</h2><i></i>${btn('Fermer ×','dismiss')}</div>${hint(esc(z.vue)+' · '+esc(z.cas)+' · '+z.cloture+' · '+(z.apres_revelation?'Rétrospectif ou futur déjà vu':'Masqué, sans protocole de collecte'))}
 <p>Notes privées au navigateur, sans effet sur le modèle ni utilisation IRL. Les exemples choisis dans les résultats restent rétrospectifs. Exportez pour conserver une copie.</p>
 ${storageOK?'':hint('Stockage local indisponible. Exportez avant de fermer.',true)}
 <form id="noteForm"><label>Observation<textarea id="obs" required maxlength="5000"></textarea></label><label>Expérience proposée<textarea id="experiment" required maxlength="5000"></textarea></label><label>Changements à tester<input id="params" maxlength="1000"></label><div class="menu"><button class="go">Enregistrer</button></div></form>
 ${row(btn('Copier en Markdown','copyNotes'),...['md','csv','json'].map(k=>btn('Exporter '+k.toUpperCase(),'download',k)))}<span id="feedback" role="status"></span>`+
 notes.slice().reverse().map(n=>details(esc(n.cas)+' · '+esc(n.date),pre(n))).join('');
 e.querySelector('form').onsubmit=event=>{
 event.preventDefault();notes.push({...z,date:new Date().toISOString(),observation:$('obs').value,experience:$('experiment').value,modifications:$('params').value});
 if(storageOK)try{localStorage.setItem(storageKey,JSON.stringify(notes))}catch{storageOK=false}
 notebook();$('feedback').textContent=storageOK?'Enregistré sur cet appareil.':'En mémoire seulement.'
 };
 if(!e.open)e.showModal()
}
