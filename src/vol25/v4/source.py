"""Clôtures filtrées à la lecture. Les fins de segments ne sont pas des variables."""
import numpy as np
import pandas as pd
from V4_VOL25 import pilote as kit
from vol25.v2.runner import Campaign
from .paths import A,CAL,TEST,V3,RESERVED,R,RUNS,epoch,read,save,table,atomic,utc,sha,Path

OLD=V3/"stats/episodes.parquet"
Q=A/"quarantine.json"

def quarantine():
    s=pd.read_parquet(OLD)
    def trace(l,r):
        direct=s.loc[(s.episode<=r)&(s['last']>=l)]
        ext=s.loc[s.cluster.isin(direct.cluster)]
        a,b=min(l,int(ext.episode.min())),max(r,int(ext['last'].max()))
        return dict(calendar=[l,r],blocked=[a,b],utc=[utc(a),utc(b)],
                    direct=direct.episode.tolist(),connected=ext.to_dict('records'))
    q=dict(source=str(OLD),sha=sha(OLD),boundaries=[trace(x,x) for x in (CAL,TEST)])
    for run,stop in zip(RUNS,['2024-02-06','2024-03-20']):
        q[run]=trace(epoch('2023-12-28'),epoch(stop))
    assert len(q['main']['direct'])==7
    if Q.exists() and read(Q)!=q:
        raise ValueError("Ne pas changer le périmètre sous le même identifiant")
    save(Q,q)

def cuts(run):
    q=read(Q)
    return [tuple(x["blocked"]) for x in [*q['boundaries'],q[run]]]

def admissible(t,intervals):
    ok=(t>epoch("2020-01-01"))&(t<RESERVED)
    for a,b in intervals:
        ok&=(t<a)|(t>b)
    return ok

def build(t,p,intervals):
    if not admissible(t,intervals).all(): raise ValueError("Source hors périmètre")
    kit.validate(t//60,p)
    if (t%60!=0).any(): raise ValueError("M1 non alignée")
    part=np.searchsorted([CAL,TEST],t)
    first=np.r_[True,(np.diff(t)!=60)|(np.diff(part)!=0)]
    seg=np.cumsum(first)-1
    m=pd.DataFrame(p,columns=list("ohlc"))
    m['t']=t
    m['part']=pd.Categorical.from_codes(part,['train','cal','test']).astype(str)
    m['segment']=seg
    i=np.flatnonzero(t%14400==0)
    g=m.loc[i,['t','part','segment']].reset_index(drop=True)
    g['i']=i
    lengths=i-np.flatnonzero(first)[seg[i]]+1
    g['prefix20']=lengths>=4800
    g['context_ok']=lengths>=10081
    limits=np.array(sorted(set([CAL,TEST,RESERVED]+[a for a,b in intervals])))
    g['window_ok']=g.t+20161*60<limits[np.searchsorted(limits,t[i])]
    g['eligible']=g.context_ok & g.prefix20 & g.window_ok
    for period,ok in [(4800,g.prefix20),(10081,g.context_ok)]:
        start=g.t-period*60
        # Le kit exclut même les contacts ponctuels avec la borne finale.
        for a,b in intervals:
            ok &= ~((start<=b)&(g.t>=a))
        name='context' if period==10081 else 'pilot'
        g[name+'_start']=np.where(ok,start,-1)
        g['context_ok' if period==10081 else 'prefix20']=ok
    g['eligible']=g.context_ok & g.prefix20 & g.window_ok
    g['price']=p[i,-1]/100
    g['ratio']=16000/g.price
    g['trend24']=np.nan
    z=i[g.context_ok]
    g.loc[g.context_ok,'trend24']=np.log(p[z,-1]/p[z-1440,-1])
    for k,name in [(1440,'vol24'),(10080,'vol7')]:
        g[name]=np.nan
        # Réduction locale sans état partagé entre segments ni annulation cumulative.
        g.loc[g.context_ok,name]=[np.linalg.norm(np.diff(np.log(p[j-k:j+1,-1]))) for j in z]
    return m,g

def prepare(run):
    intervals=cuts(run)
    starts=[epoch("2020-01-01")]+[b for a,b in intervals]
    stops=[a for a,b in intervals]+[RESERVED]
    dnf=[[("time",">",a-60),("time","<",b-60)] for a,b in zip(starts,stops)]
    data=pd.read_parquet(R/"bars.parquet",filters=dnf,columns=['time','open','high','low','close'])
    t=data.pop("time").to_numpy(dtype=np.int64)+60
    raw=data.to_numpy()*100
    if not np.allclose(raw,np.rint(raw),atol=1e-5,rtol=0): raise ValueError("Pas non centésimal")
    p=np.rint(raw).astype('int64')
    m,g=build(t,p,intervals)
    dest=A/run
    table(dest/'m1.parquet',m)
    table(dest/'grid.parquet',g)
    def export(tmp):
        with tmp.open('wb') as f: np.savez(f,time=t//60,ohlc_cents=p)
    atomic(dest/'m1.npz',export)
    summary=dict(m1=len(m),segments=m.segment.nunique(),h4=len(g),eligible=int(g.eligible.sum()),
        filters=dnf,first=utc(t.min()),last=utc(t.max()),parts=g.groupby('part').eligible.agg(['size','sum']).to_dict('index'))
    save(dest/'source.json',summary)
    print(run,summary,flush=True)

def main():
    with Campaign(A/'state/source') as c:
        c.stage("quarantine",quarantine,inputs=[OLD,Path(__file__)],outputs=[Q],params={})
        for r in RUNS:
            c.stage(r,lambda:prepare(r),inputs=[Q,Path(__file__)],params={"source_size":(R/'bars.parquet').stat().st_size,
                "mtime":(R/'bars.parquet').stat().st_mtime_ns},outputs=[A/r/n for n in ['source.json','grid.parquet','m1.parquet','m1.npz']])

if __name__=="__main__": main()
