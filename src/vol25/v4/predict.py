"""Prévisions gelées séparées des issues de test. Aucune ligne de cible postérieure en ajustement."""
import json,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from V4_VOL25 import pilote
from vol25.v2.runner import Campaign
from .simple import features
from .structural import structural
from .paths import A,D,TEST,CAL,FEATURES,H,RUNS,epoch,Path,authorize,table,save,read,csv,sha

FOLDS=[epoch(q) for q in ['2021-01-08','2021-03-22','2021-08-18']]+[CAL]
SIDES=(-1,1)
BRANCHES=('simple','deep','classic')

def data(run):
    root=A/run
    g=pd.read_parquet(root/'grid.parquet')
    # Aucun statut, MFE, ou indicateur de censure postérieur à la calibration.
    l=pd.read_parquet(root/'events/labels.parquet',filters=[('t','<',TEST)],
        columns=['t','side','observed']+[f'{q}_{h}' for q in ['y','race'] for h in H])
    assert l.t.max()<TEST
    return g,{d:l[l.side==d].set_index('t').reindex(g.t) for d in SIDES}

def outcome(y,q,h):
    z=y[f'{q}_{h}']
    good=(y.observed>=h)&z.isin([0,1,2])
    return np.where(good,(z==1).astype(float),np.nan)

def encode(family,train):
    classes=np.unique(family[train & (family>=0)])
    return (family[:,None]==classes).astype(float),classes

def model(train,y,x,c,fallback):
    ok=train & np.isfinite(y)
    if ok.sum()<30 or len(np.unique(y[ok]))<2:
        p=float(y[ok].mean()) if ok.any() else fallback
        return np.full(len(x),p),dict(n=ok.sum(),fallback=p)
    scaler=StandardScaler().fit(x[ok])
    m=LogisticRegression(C=c,max_iter=500,tol=1e-9).fit(scaler.transform(x[ok]),y[ok])
    scores=m.decision_function(scaler.transform(np.nan_to_num(x)))
    return expit(scores),dict(n=ok.sum(),mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
        beta=m.coef_[0].tolist(),intercept=m.intercept_[0],C=c)

def calibrate(train,cal,y,x,c):
    raw,fit=model(train,y,x,c,.5)
    use=cal & np.isfinite(y)
    base=train & np.isfinite(y)
    prior=float(y[use].mean()) if use.any() else float(y[base].mean()) if base.any() else .5
    if use.sum()<30 or len(np.unique(y[use]))<2 or 'fallback' in fit:
        return np.full(len(x),prior),dict(train=fit,cal=dict(n=use.sum(),fallback=prior))
    raw=np.clip(raw,1e-12,1-1e-12)
    margin=np.log(raw/(1-raw)).reshape(-1,1)
    m=LogisticRegression(C=1,max_iter=500,tol=1e-9).fit(margin[use],y[use])
    pred=m.predict_proba(margin)[:,1]
    return pred,dict(train=fit,cal=dict(n=use.sum(),beta=m.coef_[0,0],intercept=m.intercept_[0]))

def internal(run):
    root=A/run
    g,l=data(run)
    raw=features(root,g)
    x=g[FEATURES].to_numpy()
    t=g.t.to_numpy()
    rows=[]
    for a,b in zip(FOLDS,FOLDS[1:]):
        tr=(t+20161*60<a)&g.eligible.to_numpy()
        va=(g.context_start.to_numpy()>=a)&(t+20161*60<b)&g.eligible.to_numpy()
        bank=g.prefix20.to_numpy()&(t+20161*60<a)
        indices=np.flatnonzero(bank|va)
        f,_,_=pilote.learn(raw[indices],np.where(bank[indices],'decouverte','validation'))
        ids=np.full(len(g),-2)
        ids[indices]=f
        z=np.column_stack([x,encode(ids,bank)[0]])
        for d in SIDES:
            y=outcome(l[d],'y',20160)
            j=np.flatnonzero(va&np.isfinite(y))
            for c in [.1,1.,10.]:
                base,_=model(tr,y,x,c,.5)
                aug,_=model(tr,y,z,c,.5)
                rows.append(pd.DataFrame(dict(t=t[j],side=d,start=a,end=b,last_train=t[tr].max(),C=c,
                    family=ids[j],y=y[j],p_ctx=base[j],p=aug[j])))
    f=pd.concat(rows,ignore_index=True)
    assert len(f) and not f.duplicated(['t','side','C']).any()
    f['brier']=(f.p_ctx-f.y)**2
    score=f.groupby('C').brier.mean()
    table(root/'scores/oof.parquet',f)
    save(root/'scores/choice.json',dict(C=score.idxmin(),brier=score.to_dict(),folds=FOLDS))

def rates(f,y,train,cal):
    use=cal&np.isfinite(y)
    old=train&np.isfinite(y)
    prior=y[use].mean() if use.any() else y[old].mean() if old.any() else .5
    codes,idx=np.unique(f,return_inverse=True)
    n=np.bincount(idx[use],minlength=len(codes))
    w=np.bincount(idx[use],weights=y[use],minlength=len(codes))
    n[codes<0]=0
    w[codes<0]=0
    return prior,((w+30*prior)/(n+30))[idx],n[idx]

def batch(args):
    run,branch,methods,tag=args
    root=A/run
    folder=root/'scores'
    g,l=data(run)
    x=g[FEATURES].to_numpy()
    ok=g.eligible.to_numpy()
    train=ok & (g.t.to_numpy()<CAL)
    cal=ok & (g.part.to_numpy()=='cal')
    query=(g.part.to_numpy()=='test')
    choice=read(folder/'choice.json')['C']
    variants=[('y',20160)]+([(q,h) for q in ['y','race'] for h in H if (q,h)!=('y',20160)] if 'pilot' in methods else [])
    forecasts=[]
    horizons=[]
    params={}
    bank=pd.read_parquet(root/branch/'assign.parquet',filters=[('method','in',methods)])
    for q,h in variants:
        for d in SIDES:
            y=outcome(l[d],q,h)
            prior,fit=calibrate(train,cal,y,x,choice)
            params[f'ctx_{q}_{h}_{d}']=fit
            for name in methods if (q,h)==('y',20160) else ['pilot']:
                a=bank.loc[bank.method==name,['t','family','distance','ref_t']].sort_values('t').reset_index(drop=True)
                assert np.array_equal(g.t,a.t) and (a.ref_t<CAL).all(),name
                f=a.family.to_numpy(dtype=int)
                values,classes=encode(f,train)
                if len(classes)>1:
                    p,mod=calibrate(train,cal,y,np.column_stack([x,values]),choice)
                    p=np.where(np.isin(f,classes),p,prior)
                else:p,mod=prior,dict(fallback='context')
                params[f'{name}_{q}_{h}_{d}']=dict(classes=classes.tolist(),model=mod)
                freq,family,n=rates(f,y,train,cal)
                out=a.loc[query].copy()
                out['side']=d
                out['method']=name
                out['p_ctx']=np.where(ok,prior,np.nan)[query]
                out['p']=np.where(ok,p,np.nan)[query]
                out['p_freq']=freq
                out['p_family']=family[query]
                out['cal_n']=n[query]
                if name=='pilot':
                    horizons.append(out.assign(target=q,minutes=h))
                if (q,h)==('y',20160):forecasts.append(out)
    output=folder/'shards'/branch
    table(output/f'{tag}.parquet',pd.concat(forecasts,ignore_index=True))
    save(output/f'{tag}.json',params)
    if horizons:table(output/'horizons.parquet',pd.concat(horizons,ignore_index=True))

def score(run,branch):
    root=A/run
    methods=sorted(pd.read_parquet(root/branch/'assign.parquet',columns=['method']).method.unique())
    with ProcessPoolExecutor(6,mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(batch,[(run,branch,methods[j:j+12],j) for j in range(0,len(methods),12)]))

def assemble(run,branches=BRANCHES):
    root=A/run
    dest=root/'scores'
    g=pd.read_parquet(root/'grid.parquet',filters=[('part','=','test')])
    ref=pd.read_parquet(dest/'v3.parquet')
    ref=ref.merge(g,on='t',validate='m:1')
    f=pd.concat([pd.read_parquet(p) for b in branches for p in sorted((dest/'shards'/b).glob('[0-9]*.parquet'))],ignore_index=True)
    assert not f.duplicated(['t','side','method']).any()
    assert len(f)==len(ref)*f.method.nunique()
    f=f.merge(ref,on=['t','side'],validate='m:1')
    assert f.p.notna().equals(f.eligible) and f.p_ctx.notna().equals(f.eligible)
    table(dest/'predictions.parquet',f)
    table(dest/'horizons.parquet',pd.read_parquet(dest/'shards/simple/horizons.parquet'))
    save(dest/'frozen.json',{k:sha(dest/k) for k in ['predictions.parquet','horizons.parquet']})

def evaluate(run):
    root=A/run
    dest=root/'scores'
    for p,d in read(dest/'frozen.json').items():assert sha(dest/p)==d
    f=pd.read_parquet(dest/'predictions.parquet')
    l=pd.read_parquet(root/'events/labels.parquet',filters=[('t','>=',TEST)])
    e=pd.read_parquet(root/'events/h4_periods.parquet',filters=[('t','>=',TEST)])
    frame=f.merge(l,on=['t','side','i'],validate='m:1').merge(e,on=['t','side'],validate='m:1')
    assert len(frame)==len(f)
    table(root/'evaluation.parquet',frame)

def main(profile,branches=BRANCHES):
    authorize(profile)
    for run in RUNS:
        r=A/run
        dest=r/'scores'
        code=[Path(__file__),Path(__file__).with_name('structural.py'),D/'GEL.sha256']
        inputs=code+[r/'m1.parquet',r/'m1.npz',r/'grid.parquet',r/'events/labels.parquet',r/'events/h4_periods.parquet']
        with Campaign(dest) as c:
            c.stage('v3',lambda:structural(run),inputs=inputs,outputs=[dest/k for k in ['v3.parquet','v3_cells.csv']])
            c.stage('choice',lambda:internal(run),inputs=inputs,outputs=[dest/k for k in ['oof.parquet','choice.json']])
            manifests=[]
            for b in branches:
                shard=dest/'shards'/b
                c.stage('forecast-'+b,lambda:score(run,b),inputs=inputs+[dest/'choice.json',r/b/'assign.parquet'],outputs=[shard])
                manifests.append(shard)
            if set(branches)==set(BRANCHES):
                files=[dest/k for k in ['predictions.parquet','horizons.parquet','frozen.json']]
                c.stage('assemble',lambda:assemble(run),inputs=code+manifests+[dest/'v3.parquet',r/'grid.parquet'],outputs=files)
                c.stage('evaluate',lambda:evaluate(run),inputs=inputs+files,outputs=[r/'evaluation.parquet'])

if __name__=='__main__':
    import sys
    main(sys.argv[1],sys.argv[2:] or BRANCHES)
