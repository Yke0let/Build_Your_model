async () => {
 // Copie en mémoire. Le fournisseur substitue aussi les blocs non encore lus.
 const clock=stamp(S.i), i=S.i, g=F.start+i;
 const save={B,T,G,M,get},changed={},loaded={};
 const snapshot=async()=>{
   let pages=[];
   for(let n=0;n<9;n++){
     S.node=n;await render();
     if($('work').textContent)throw Error($('work').textContent);
     // Inclut HTML des panneaux repliés, aria-label, title, SVG et les textes.
     const html=[document.title,$('filters').outerHTML,$('nav').outerHTML,$('app').outerHTML].join('');
     const hash=new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(html)));
     pages.push(Array.from(hash,x=>x.toString(16).padStart(2,'0')).join(''));
   }
   return pages;
 };
 const before=await snapshot();
 try{
   const price=a=>{
     const z=a.slice(),n=upper(a,clock)+1;
     for(let j=n;j<z.length/5;j++){z[j*5]+=1;z.fill(171717171,j*5+1,j*5+5)}
     return z
   };
   B=price(B); G=G.slice();
   for(let j=0;j<F.signals.length;j++)G.fill(-7,j*F.n+i+1,(j+1)*F.n);
   T=T.filter(z=>z.decision<=i).map(z=>{
     if(z.exit_time<=clock)return z;
     let v={...z,exit_time:clock+600,exit_price:1888888,net:999999,mfe:777777,b:i+10,gross:888888,reason:'FUTUR_INTERDIT',first_target:clock+1};
     if(v.fill_time>clock)Object.assign(v,{fill_time:clock+300,entry_price:999999});
     return v
   });
   M={...M,review:{stale:M.review.stale.filter(z=>z.decision_time<=clock),rejections:[]}};
   for(const k of ['eco','paired','calibration','curves','perf','inc','legs','alerts','books','numeric','contrasts','families','calAudit','drift','triggers'])M[k]=[];
   get=async(k,t)=>{
     if(k in loaded)return loaded[k];
     const raw=await save.get(k,t);
     let z=raw.slice(),a=0;
     if(k.startsWith('bar-'))z=price(raw);
     else if(/^(raw|features|aux)-/.test(k)){
       const width=k.startsWith('raw')?F.raw.length*2:k.startsWith('aux')?139:M.layout.features.length;
       a=Math.max(0,(i+1-(+k.split('-').at(-1))*4096)*width);z.fill(-123456,a)
     }else if(k.startsWith('origin-')){a=i+1;z.fill(-1,a)}
     else if(k.startsWith('bank-')){
       a=upper(raw,g,30)+1;for(let j=a;j<z.length/30;j++)z.fill(-1,j*30+1,j*30+30)
     }else if(k.startsWith('labels-')){a=g*7;z.fill(-42,a)}
     else if(k.startsWith('edge-')){a=i*3;z.fill(-42,a)}
     else if(k.startsWith('prob-')){a=(i+1)*2;z.fill(-42,a)}
     else if(k.startsWith('transition-')||k.startsWith('rl-'))z=z.filter(r=>r.decision_time<=clock);
     else throw Error('Bloc imprévu '+k);
     loaded[k]=z;changed[k]=Math.max(0,z.length-a);return z
   };
   const after=await snapshot();
   return {i,g,clock,before,after,equal:before.every((v,j)=>after[j]===v),blocks:Object.keys(changed),futureMinutes:F.n-i-1}
 }finally{B=save.B;T=save.T;G=save.G;M=save.M;get=save.get;S.node=5;await render()}
}
