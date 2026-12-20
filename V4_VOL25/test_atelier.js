/* Contrôles JavaScript sans serveur ni navigateur. Réservé au HTML produit par le pilote. */
const fs=require("node:fs");
const vm=require("node:vm");
const path=process.argv[2];
const html=fs.readFileSync(path,'utf8');
const script=html.match(/<script>([\s\S]+?)<\/script>/)[1];
function element(id){
    const arr=[];
    return {id,children:arr,innerHTMLValue:'',
        set innerHTML(v){this.innerHTMLValue=v;arr.length=0;},get innerHTML(){return this.innerHTMLValue;},
        append(x){arr.push(x);},add(x){arr.push(x);},classList:{toggle(){}},setAttribute(){},
        click(){this.onclick();}};
}
const elements=Object.fromEntries(Array.from(html.matchAll(/ id="([^"]+)"/g),m=>[m[1],element(m[1])]));
let ctx={document:{getElementById:id=>elements[id],createElement:element},Option:function(text,i){this.text=text;this.index=i;}};
const cases=vm.runInNewContext(script+`
let n=0;
for(let id of ['up','down']){
 el(id).click();
 for(let i=0;i<8;i++){
  el('families').children[i].click();
  for(let j=0;j<el('choice').children.length;j++){
   el('choice').onchange({target:{value:j}});
   if(el('bars').innerHTML.includes("polyline"))throw Error("Le futur apparaît avant la demande");
   el('reveal').click();
   if(!el('bars').innerHTML.includes("polyline")||/NaN|undefined|Infinity/.test(el("bars").innerHTML))throw Error("Tracé invalide");
   el('reveal').click();
   if(el('bars').innerHTML.includes("polyline"))throw Error("Le futur reste visible");
   n++;
  }
 }
}
n;`,ctx,{timeout:5000});
if(!cases)throw Error("Aucun aperçu");
console.log(cases,'cas vérifiés en JavaScript, sans rendu graphique.');
