const ink='#136b87',red='#bd463b',mint='#00806a',gold='#ac650d',gray='#dbe6eb';
function plot(w,h,body,title){return `<svg class="plot" role="group" aria-label="${esc(title)}" viewBox="0 0 ${w} ${h}">${body}</svg>`}
const line=(x,y,X,Y,color=gray,d='',width=1)=>`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${color}" stroke-dasharray="${d}" stroke-width="${width}"/>`;
const txt=(x,y,s,anchor='start',c='')=>`<text x="${x}" y="${y}" text-anchor="${anchor}" style="fill:${c}">${esc(s)}</text>`;
const target=(label,cmd,v,body)=>`<g tabindex="0" role="button" aria-label="${esc(label)}" ${act(cmd,v)}><title>${esc(label)}</title>${body}</g>`;
const pathD=pts=>pts.map(([x,y],i)=>(i?'L':'M')+x.toFixed(1)+' '+y.toFixed(1)).join('');
const path=(pts,c,d='')=>`<path d="${pathD(pts)}" fill="none" stroke="${c}" stroke-width="2" stroke-dasharray="${d}"/>`;
function scale(lo,hi,height){
 let pad=(hi-lo)*.06||1;lo-=pad;hi+=pad;
 return v=>12+(height-40)*(hi-v)/(hi-lo)
}
function axis(y,w,lo,hi){
 let out='';for(let j=0;j<5;j++){let p=lo+(hi-lo)*j/4;out+=line(4,y(p),w-69,y(p))+txt(w-3,y(p)+4,fmt(p,hi-lo>80?0:3),'end')}return out
}
function candles(data,tf,t,count,events=[],levels=[],cmd='candle',start=null,narrow=false){
 const end=upper(data,t),a=start??Math.max(0,end-count+1),n=end-a+1;
 if(n<=0)return hint('Aucune clôture disponible');
 const mobile=innerWidth<700,w=mobile?360:narrow?615:900,h=mobile?259:narrow?265:295,step=(w-75)/n,x=i=>4+step*(i-a+.5);
 const ids=Array.from({length:n},(_,j)=>a+j).filter(i=>data[5*i+1]>0);
 if(!ids.length)return hint('Fenêtre sans prix');
 const hi=Math.max(...ids.map(i=>data[i*5+2]/100),...levels.map(l=>l[0])),lo=Math.min(...ids.map(i=>data[i*5+3]/100),...levels.map(l=>l[0]));
 const y=scale(lo,hi,h);let s=axis(y,w,lo,hi);
 for(const i of ids){
  const [time,o,H,L,c]=data.slice(5*i,5*i+5),p=x(i),col=c<o?red:mint,bw=Math.max(.7,step*.66);
  if(i>a&&(!data[5*(i-1)+1]||tf==='M1'&&time-data[5*(i-1)]!==60))s+=line(p-step/2,10,p-step/2,h-27,gold,'3 2',2);
  const label=`${tf} · ${utc(time)} UTC · O ${o/100} H ${H/100} B ${L/100} C ${c/100}`;
  s+=target(label,cmd,time,line(p,y(H/100),p,y(L/100),col)+`<rect x="${p-bw/2}" y="${y(Math.max(o,c)/100)}" width="${bw}" height="${Math.max(1,Math.abs(y(o/100)-y(c/100)))}" fill="${c<o?col:'white'}" stroke="${col}"/><rect x="${p-step/2}" width="${step}" y="10" height="${h-36}" fill="transparent"/>`)
 }
 for(const [p,label,color,d] of levels)s+=line(4,y(p),w-69,y(p),color,d,1.6)+txt(7,y(p)-3,label,'start',color);
 let lane=0;
 for(const [time,label,color] of events){
  if(!time||time>t||time<data[a*5])continue;
  let j=upper(data,time);if(data[j*5]<time)j++;
  const p=Math.min(w-69,x(j));s+=target(label+' · '+utc(time),cmd,time,line(p,10,p,h-28,color,'4 2',1.5)+txt(clamp(p,20,w-90),16+14*(lane++%5),label,'middle',color))
 }
 s+=txt(4,h-5,utc(data[a*5]))+txt(w-2,h-5,utc(data[end*5]),'end');
 return `<div class="chart-title">${tf} · ${ids.length} bougies closes · dernier cours ${fmt(data[5*ids.at(-1)+4]/100)}</div>`+plot(w,h,s,'Bougies '+tf)
}
function bars(xs,top){
 top=top||Math.max(...xs.map(x=>x[1]),1e-9);
 return '<div class="bars">'+xs.map(([k,v,label,cmd,id,c])=>`<span>${k}</span><button class="bar" aria-label="${esc(k+' '+label)}" ${act(cmd,id)}><b style="width:${clamp(100*v/top,.5,100)}%;background:${c||mint}"></b></button><b>${label}</b>`).join('')+'</div>'
}
function graph(series,{diag=false,limits=[],title='',xmin=0,xmax=null,lo=0,hi=0,dots=false,xname='',mark=null}={}){
 let points=series.flatMap(z=>z.pts).filter(p=>Number.isFinite(p[1]));
 if(!points.length)return hint(na);
 const w=innerWidth<700?360:620,h=266;
 xmax=xmax??Math.max(...points.map(p=>p[0]),1);lo=Math.min(lo,...points.map(p=>p[1]));hi=Math.max(hi,...points.map(p=>p[1]));
 const x=v=>8+(w-85)*(v-xmin)/(xmax-xmin||1),y=scale(lo,hi,h);
 let out=axis(y,w,lo,hi);
 if(diag)out+=line(x(0),y(0),x(Math.min(xmax,hi)),y(Math.min(xmax,hi)),ink,'5 4');
 if(mark!=null)out+=line(x(mark),12,x(mark),h-25,gold,'2 3');
 for(const l of limits)out+=line(4,y(l),w-70,y(l),gold,'4 3');
 for(let z of series){
  const pts=z.pts.filter(p=>Number.isFinite(p[1]));
  if(!dots)out+=path(pts.map(([a,b])=>[x(a),y(b)]),z.c,z.d);
  for(let [a,b,cmd,v,label] of pts){
   out+=target(label||z.name+' · '+fmt(a)+' / '+fmt(b),cmd,v,`<circle cx="${x(a)}" cy="${y(b)}" r="${dots?4:pts.length>80?2.6:4.5}" fill="${z.c}" fill-opacity=".82"/>`)
  }
 }
 out+=txt(5,h-5,fmt(xmin))+txt(w/2,h-5,xname,'middle')+txt(w-5,h-5,fmt(xmax),'end');
 return plot(w,h,out,title)+'<div class="legend">'+series.map(z=>`<b style="color:${z.c}">${z.d?'┄':'●'} ${z.name}</b>`).join('')+'</div>'
}
function levels(tr){
 const d=tr.side,p=tr.entry_price;
 return [[p,'E',ink,''],[p+d*16000,'◆ strict',mint,'6 3'],[p-d*8000,'× stop',red,'2 3']]
}
function tradeMarks(tr){return [[tr.trigger_time,'A',ink],[tr.decision_time,'D',gold],[tr.fill_time,'E',ink],[tr.first_target,'◆',mint],[tr.exit_time,'×',red]]}
function priceStrip(g,future=false,tf='M1',count=50){
 const start=Math.max(0,g-count+1);
 return candles(B,tf,rawTime(future?Math.min(g+count,B.length/5-1):g),count,[[rawTime(g),'D',gold]],[],'inspect',start,true)
}
