"""Pilote du kit inchangé et parité historique, sans recherche optionnelle."""
import os,time,tempfile,subprocess,sys
from pathlib import Path
import pandas as pd
import numpy as np
from V4_VOL25 import pilote as kit
from vol25.v2.runner import Campaign
from .paths import A,D,KIT,RUNS,read,save,ensure,sha
from .source import cuts

P=A/'pilot'

def reference(run):
    source=A/run/'m1.npz'
    with np.load(source,allow_pickle=False) as z:
        t,p=z['time'],z['ohlc_cents']
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        out=Path(tmp)/"pilot"
        old=kit.CUTS
        try:
            kit.CUTS=old+[(a//60,b//60) for a,b in cuts(run)]
            kit.run(t,p,out,4,run)
        finally:
            kit.CUTS=old
        target=P/run
        if target.exists():
            target.rename(P/f"prior-{run}-{time.time_ns()}")
        out.rename(target)

def inspect(run):
    dest=P/run
    for f,d in read(dest/'empreintes.json').items():
        assert sha(dest/f)==d
    z=pd.read_csv(dest/'observations.csv')
    z['t']=pd.to_datetime(z.decision_utc,utc=True).astype('datetime64[ns, UTC]').astype('int64')//10**9
    z['side']=z.sens.map({'hausse':1,'baisse':-1})
    g=pd.read_parquet(A/run/'grid.parquet')
    assert np.array_equal(z.t.unique(),g.loc[g.prefix20 & g.window_ok,'t'])
    l=pd.read_parquet(A/run/'events/labels.parquet')
    q=z.merge(l,on=['t','side'],validate='1:1')
    assert len(z)==len(q) and (q.fenetre_complete==q.complete).all()
    assert (q.depassement==q.y).all()
    assert (q.ordre_avec_barriere==q.race.map(dict(enumerate(kit.STATUS))|{-1:'censure'})).all()
    for a,b in [('minute_cible','hit'),('minute_adverse','bad')]:
        assert (q[a].fillna(0)==q[b].where(q[b]<=kit.H,0)).all()
    return len(z)

def interrupt(root,halt=False):
    # Interruption brutale après un lot validé puis au milieu du deuxième lot.
    with np.load(A/'main/m1.npz',allow_pickle=False) as z:
        t,p=z['time'][:120000],z['ohlc_cents'][:120000]
    rows,x,_=kit.candidates(t,p)
    with Campaign(root) as c:
        for j in range(3):
            out=root/f"{j}.json"
            def lot():
                y=kit.labels(t,p,rows[64*j:64*(j+1)],1,root)
                if halt and j==1:
                    os._exit(75)
                save(out,y)
            c.stage(f'b{j}',lot,outputs=[out])

def verify():
    with tempfile.TemporaryDirectory(dir=P) as tmp:
        a,b=Path(tmp)/'resume',Path(tmp)/'continuous'
        cp=subprocess.run([sys.executable,'-m','vol25.v4.pilot','interrupt',str(a)])
        assert cp.returncode==75
        interrupt(a)
        interrupt(b)
        assert '"cached"' in (a/'journal.jsonl').read_text()
        assert all(sha(a/f'{i}.json')==sha(b/f'{i}.json') for i in range(3))
        save(P/'restart.json',dict(exit=75,cache=True,lots=3,identical=True,
            journal=(a/'journal.jsonl').read_text().splitlines()))
    checks={r:inspect(r) for r in RUNS}
    log=A/'logs/kit.log'
    assert 'Ran 17 tests' in log.read_text() and '64 cas vérifiés' in log.read_text()
    files=[log,P/'restart.json',*[P/r/name for r in RUNS for name in ['observations.csv','parametres.npz']]]
    save(P/'validation.json',dict(valid=True,protocol=sha(D/'GEL.sha256'),compared=checks,
        evidence={str(k):sha(k) for k in files}))

def main():
    ensure()
    with Campaign(P) as c:
        for r in RUNS:
            c.stage(r,lambda:reference(r),inputs=[D/'GEL.sha256',A/r/'m1.npz',KIT/'pilote.py'],outputs=[P/r])
        c.stage('verify',verify,inputs=[Path(__file__),D/'GEL.sha256',*[P/r for r in RUNS],
                *[A/r/'events/labels.parquet' for r in RUNS],A/'logs/kit.log'],outputs=[P/'restart.json',P/'validation.json'])

if __name__=='__main__':
    if sys.argv[1:2]==['interrupt']: interrupt(Path(sys.argv[2]),True)
    else:main()
