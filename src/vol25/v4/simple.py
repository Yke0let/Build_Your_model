"""Descripteurs, contrôle de niveau et réplication exacte des prototypes du pilote."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from V4_VOL25 import pilote
from vol25.v2.runner import Campaign
from .paths import A,D,Path,RUNS,table,save,atomic,authorize,csv,read

def features(root,g):
    with np.load(root/'m1.npz',allow_pickle=False) as z:
        p=z['ohlc_cents']
    x=np.zeros((len(g),240))
    mask=g.prefix20.to_numpy()
    x[mask]=[pilote.descriptor(p[j+1-4800:j+1]) for j in g.i[mask]]
    return x

def assignment(x,t,valid,train,name,parameters=None):
    fit=train & valid
    d=np.full(len(t),np.nan)
    f=np.full(len(t),-2)
    ref=np.full(len(t),-1)
    if parameters is None and (fit.sum()<40 or np.unique(x[fit],axis=0).shape[0]<8):
        return pd.DataFrame(dict(t=t,method=name,family=f,distance=d,ref_t=ref)),None
    if parameters is None:
        scale=StandardScaler().fit(x[fit])
        mean,std=scale.mean_,scale.scale_
        centers=KMeans(n_clusters=8,n_init=3,random_state=42).fit(scale.transform(x[fit])).cluster_centers_
    else:
        mean,std,centers=parameters
    z=(x[valid]-mean)/std
    assert np.isfinite(z).all()
    distances=np.stack([np.linalg.norm(z-c,axis=1) for c in centers],axis=1)
    f[valid]=distances.argmin(1)
    d[valid]=distances.min(1)
    for k in range(8):
        ii=np.flatnonzero(fit & (f==k))
        if len(ii): ref[f==k]=t[ii[np.argmin(d[ii])]]
    return pd.DataFrame(dict(t=t,method=name,family=f,distance=d,ref_t=ref)),(mean,std,centers)

def one(args):
    run,unit=args
    root=A/run
    s=root/'scales'
    g=pd.read_parquet(root/'grid.parquet')
    train=(g.part=='train').to_numpy()
    specs=read(s/'contract.json')
    def arr(name):return np.load(s/(name+'.npy'),mmap_mode='r',allow_pickle=False)
    cases=[]
    if unit=='overview':
        x=features(root,g)
        with np.load(A/'pilot'/run/'parametres.npz') as f:
            cases.append(('pilot',x,g.prefix20.to_numpy(),[f[q] for q in ('means','scale','centres')]))
        train = train & g.window_ok.to_numpy()
        part=arr('partial')
        cases.append(('partial',part.reshape(len(g),-1),part[:,:,-1].any(1),None))
        vol=g[['ratio','vol24','vol7']].to_numpy()
        ratio=vol[:,0,None]/np.maximum(vol[:,1:],1e-12)
        cases.append(('relative',ratio,g.context_ok.to_numpy(),None))
    else:
        j=specs['units'].index(unit)
        for k,n in enumerate(specs['depths']):
            x=arr('descriptors')[:,j,k,:]
            cases.append((f'simple_{unit}_{n}',x,arr('mask')[:,j,k],None))
    output=[]
    params={}
    for name,x,mask,known in cases:
        frame,weights=assignment(x.astype(float),g.t.to_numpy(),mask,train,name,known)
        if weights is not None:
            for a,b in zip(('means','scale','centres'),weights):params[name+'_'+a]=b
        if name=='pilot':
            old=pd.read_csv(A/'pilot'/run/'observations.csv')
            assert np.array_equal(frame.family[mask & g.window_ok]+1,old.famille[::2])
        output.append(frame)
    def export(tmp):
        with tmp.open('wb') as f: np.savez(f,**params)
    dest=root/'simple/batches'
    atomic(dest/(unit+'.npz'),export)
    table(dest/(unit+'.parquet'),pd.concat(output,ignore_index=True))

def collect(root):
    s=pd.concat([pd.read_parquet(f) for f in sorted((root/'batches').glob('*.parquet'))],ignore_index=True)
    assert not s.duplicated(['method','t']).any()
    table(root/'assign.parquet',s)
    csv(root/'counts.csv',s.groupby(['method','family'],as_index=False).size())

def main(profile):
    authorize(profile)
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        for run in RUNS:
            root=A/run
            out=root/'simple'
            with Campaign(out) as c:
                units=['overview']+read(root/'scales/contract.json')['units']
                inputs=[Path(__file__),D/'GEL.sha256',root/'grid.parquet',root/'m1.npz',A/'pilot'/run/'parametres.npz',
                    *[root/'scales'/f for f in ['descriptors.npy','mask.npy','partial.npy','contract.json']]]
                c.stage('generate',lambda:list(pool.map(one,[(run,u) for u in units])),inputs=inputs,outputs=[out/'batches'])
                c.stage('collect',lambda:collect(out),inputs=[out/'batches',Path(__file__)],outputs=[out/'assign.parquet',out/'counts.csv'])

if __name__=='__main__':
    import sys
    main(sys.argv[1])
