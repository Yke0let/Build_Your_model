"""Signal et décision autonome de première entrée, aucune position ni renforcement implicite."""
import numpy as np
import pandas as pd
from vol25.v3.reference import observations,cell
from .paths import A,TEST,table,csv

def signals(m):
    frames=[]
    for _,s in m.groupby("segment",sort=False):
        if not (s.t%14400==0).any():continue
        if len(s)<241:
            f=pd.DataFrame({'t':s.loc[s.t%14400==0,'t'],'valid':False,'signal':0,
                 'motif':'historique incomplet','scale':np.nan,'momentum':np.nan})
        else:
            b=s[['o','h','l','c']].copy()/100
            b.columns=['open','high','low','close']
            b['time']=s.t-60
            f=observations(b.reset_index(drop=True))
            f=f.loc[f.t%14400==0,['t','valid','signal','motif','scale','momentum','move60','move240']]
        frames.append(f)
    return pd.concat(frames,ignore_index=True)

def classify(x,side):
    match=x.signal==side
    return np.select([~x.valid,x.signal==0,~match,x.v3_p.isna(),x.v3_p<=.33],
        ['historique_incomplet','silence','oppose','effectif_insuffisant','sous_seuil'],default='accepte')

def structural(run):
    root=A/run
    m=pd.read_parquet(root/'m1.parquet')
    g=signals(m)
    past=[('t','<',TEST-43*86400)]
    lab=pd.read_parquet(root/'events/labels.parquet',filters=past,columns=['t','side','race','race_end'])
    ep=pd.read_parquet(root/'events/h4_periods.parquet',filters=past,columns=['t','side','race_known'])
    lab=lab.merge(ep,on=['t','side'],validate='1:1')
    proof=[]
    out=[]
    for d in [-1,1]:
        x=g.copy()
        x['side']=d
        x['cell']=cell(x,d)
        x['v3_p']=np.nan
        r=x[x.valid].merge(lab,on=['t','side'])
        for k in range(4):
            z=r[(r.cell==k)&r.race.isin([0,1,2])&(r.race_end<TEST)]
            n=len(z)
            w=z[z.race==1]
            count=w.race_known.nunique()
            prob=(len(w)+1)/(n+2) if n>=80 and count>=3 else np.nan
            proof.append(dict(side=d,cell=k,n=n,successes=len(w),episodes=count,p=prob,until=z.race_end.max()))
            x.loc[(x.t>=TEST)&x.valid&(x.cell==k),'v3_p']=prob
        x['v3_reason']=classify(x,d)
        x['v3']=np.select([x.v3_reason=='accepte',x.signal==d],['accepted','refused'],default='absent')
        out.append(x[x.t>=TEST])
    z=pd.concat(out,ignore_index=True)
    csv(root/'scores/v3_cells.csv',pd.DataFrame(proof))
    table(root/'scores/v3.parquet',z)
    return z
