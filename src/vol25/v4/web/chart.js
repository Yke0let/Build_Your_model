// Grille, géométrie de bougies, étiquettes et contrôles inspirés de V2.2 web/charts.js.
const mint='#017567',red='#b24132',gold='#9e651d',blue='#28548a',gray='#dce5e6';
const plot=(w,h,body,title)=>`<svg class="plot" role="group" aria-label="${esc(title)}" viewBox="0 0 ${w} ${h}">${body}</svg>`;
const line=(x,y,X,Y,c=gray,d='',width=1)=>`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${c}" stroke-dasharray="${d}" stroke-width="${width}"/>`;
const txt=(x,y,s,anchor='start',c='')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" style="fill:${c}">${esc(s)}</text>`;
const candleLabel=(z,u)=>`${u} · ${utc(z[0])} UTC · O ${fmt(z[1]/100)} · H ${fmt(z[2]/100)} · B ${fmt(z[3]/100)} · C ${fmt(z[4]/100)}`;
function windowBars(a,n=S.depth,offset=S.offset){
 let end=Math.max(Math.min(n,a.length),a.length-offset);
 return a.slice(Math.max(0,end-n),end)
}
function limits(a,b=0,levels=[]){
 return [Math.min(...a.map(z=>z[3]/100-b),...levels.map(z=>z[0]-b)),Math.max(...a.map(z=>z[2]/100-b),...levels.map(z=>z[0]-b))]
}
function candles(a,unit,{mini=false,base=0,bounds=null,levels=[],marks=[],narrow=false}={}){
 if(!a.length)return hint('Aucune bougie complète disponible sur ce segment.');
 const w=mini?380:innerWidth<580?340:narrow?590:1030,h=mini?126:narrow||w<600?245:300,R=mini?9:74;
 const dx=(w-9-R)/a.length,x=i=>7+(i+.5)*dx;
 const [lo,hi]=bounds||limits(a,base,levels),span=(hi-lo)||1;
 const y=p=>(mini?10:26)+(h-(mini?20:60))*(hi-p)/span;
 let out='';
 if(!mini)for(let j=0;j<=4;j++){
  let p=lo+(hi-lo)*j/4;out+=line(6,y(p),w-R,y(p))+txt(w-3,y(p)+4,fmt(p,span>80?0:2),'end')
 }
 for(let i=0;i<a.length;i++){
  const z=a[i], [o,H,L,c]=z.slice(1).map(p=>p/100-base),col=c>=o?mint:red, bw=Math.max(.4,Math.min(26,dx*.67)),p=x(i);
  let shape=line(p,y(H),p,y(L),col,'',Math.min(1.2,dx))+
   `<rect x="${p-bw/2}" width="${bw}" y="${y(Math.max(o,c))}" height="${Math.max(.8,Math.abs(y(o)-y(c)))}" fill="${c<o?col:'white'}" stroke="${col}" stroke-width="${Math.min(1.5,bw)}"/>`;
  let label=candleLabel(z,unit);
  out+=mini?shape:`<g ${act('candle',label)} role="button" tabindex="${i===a.length-1?0:-1}" aria-label="${label}"><title>${label}</title>${shape}<rect x="${p-dx/2}" y="6" width="${dx}" height="${h-33}" fill="transparent"/></g>`;
 }
 for(let [v,name,c] of levels){
   let py=y(v-base);
   out+=line(6,py,w-R,py,c,'5 3',1.5)+txt(8,py-4,name+' · '+fmt(v),'start',c);
 }
 let lane=0;
 for(let [t,k,c] of marks){
  if(t<a[0][0]||t>a.at(-1)[0])continue;
  const j=a.findIndex(z=>z[0]>=t),p=x(j);
  out+=line(p,14,p,h-28,c,'3 4',1.4)+txt(clamp(p,44,w-110),13+(lane++%3)*14,k,'middle',c);
 }
 if(!mini)out+=txt(5,h-7,utc(a[0][0]))+txt(w-3,h-7,utc(a.at(-1)[0]),'end');
 return (mini?'':'<div class="chart-title">'+unit+' · '+a.length+' clôtures · '+(base?'écart au cours de décision':'cours '+fmt(a.at(-1)[4]/100))+'</div>')+plot(w,h,out,'Bougies '+unit)
}
async function bars(t,unit,depth=200,from=null){
 if(!t||t<=0)return [];
 let cover=await get('cover-'+S.run,'grid'),seg=cover.segments.find(s=>s.min<=t&&s.max>=t);
 if(!seg)return [];
 const k='bar-'+S.run+'-'+unit, idx=await get(k,'prices');
 let out=[];
 for(let j=idx.length-1;j>=0;j--){
   if(idx[j][0]>t)continue;
   if(idx[j][1]<Math.max(seg.min,from||0))break;
   let b=await get(k+'-'+j,'prices',true);
   let l=0,r=b.length/5;
   while(l<r){let m=(l+r)>>1;if(b[m*5]<=t)l=m+1;else r=m}
   for(let i=l-1;i>=0&&out.length<depth;i--){
    if(b[i*5]<Math.max(seg.min,from||0))break;
    out.push(Array.from(b.subarray(i*5,i*5+5)));
   }
   if(out.length>=depth)break;
 }
 return out.reverse();
}
const levels=z=>z.entry>0?[[z.entry,'Référence',blue],[z.entry+z.side*16000,'Cible stricte',mint],...(S.stop?[[z.entry-z.side*8000,'Adverse',red]]:[])]:[];
async function future(z){
 const a=await bars(z.follow_to,'H4',86,z.t+1);
 // Les niveaux et l'évaluation restent fondés sur les M1 exécutables.
 const hit=z.hit&&z.hit<=20160?z.fill_t+z.hit*60:0,bad=z.bad&&z.bad<=20160?z.fill_t+z.bad*60:0;
 const graph=candles(a,'H4',{levels:levels(z),narrow:true,marks:[[Math.max(a[0]?.[0]||0,hit),'Cible',mint],[Math.max(a[0]?.[0]||0,bad),'Adverse',red]].filter((q,i)=>i?bad:hit)});
 return stats([['Déplacement',outcome(z.y)],['Premier passage',race(z.race)],['MFE · unités',fmt(z.mfe)],['MAE · unités',fmt(z.mae)]])+
  hint('Ouverture '+utc(z.fill_t)+' · '+fmt(z.entry)+' · M1 suivies '+fmt(Math.min(20160,z.observed))+' / 20 160 · '+(z.complete?'suivi complet':'suivi interrompu'),!z.complete)+
  graph+hint('Contacts M1 · cible '+utc(hit)+' · adverse '+utc(bad)+'. Les marqueurs sont placés à la clôture H4 englobante. La première H4 inclut une minute avant l’entrée, seule l’évaluation M1 à compter du remplissage fait foi.')+
  (z.y===1&&z.race===2?hint('Seuil dépassé après invalidation.',true):'')
}
function ohlcPart(v,t){
 if(!v)return hint('Pas de bougie partielle exploitable.');
 return hint('Partielle séparée · ouverture '+utc(v[0])+' · '+candleLabel([t,...v.slice(1)],'arrêt'))
}
async function horizon(z){
 const h=unpack(await get('hor-'+S.run)).filter(q=>q.t===z.t&&q.side===z.side);
 return table(['Délai','Large','Course','P large','Contexte','P course','Contexte'],H.map(([n,k])=>{
  const a=h.find(q=>q.minutes===n&&q.target==='y'),b=h.find(q=>q.minutes===n&&q.target==='race');
  return [k,outcome(z['y_'+n]),race(z['race_'+n]),pct(a?.p),pct(a?.p_ctx),pct(b?.p),pct(b?.p_ctx)]
 }))
}

