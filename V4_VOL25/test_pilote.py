import unittest
import numpy as np
import pilote as v


def path(n):
    return np.full((n,4),50_000_000,dtype=np.int64)


class Mechanics(unittest.TestCase):
    def test_strict_in_both_directions(self):
        for sign in (1,-1):
            for shift in (-1,0,1):
                p=path(2)
                p[1,1 if sign==1 else 2]+=sign*(v.A+shift)
                self.assertEqual(v.outcome(p,sign,2)[0],int(shift>0))

    def test_not_same_targets(self):
        for s in (1,-1):
            p=path(3)
            p[1,2 if s==1 else 1]-=s*v.B
            p[2,1 if s==1 else 2]+=s*(v.A+1)
            self.assertEqual(v.outcome(p,s,3),(1,"adverse",3,2))

    def test_ambiguity_and_open(self):
        p=path(2)
        p[1,1]+=v.A+1
        p[1,2]-=v.B
        self.assertEqual(v.outcome(p,1,2)[1],"ambigu")
        p[1,0]=p[1,1]
        self.assertEqual(v.outcome(p,1,2)[1],"cible")
        p[1,0]=p[1,2]
        self.assertEqual(v.outcome(p,1,2)[1],"adverse")

    def test_latency(self):
        t=np.arange(101,106,dtype=np.int64)
        p=path(5)
        p[1,1]+=v.A+1
        self.assertEqual(v.evaluate_row(p,t,0,5)[0][0],-1)
        p[2,1]+=v.A+1
        self.assertEqual(v.evaluate_row(p,t,0,5)[0][2],1)

    def test_hole(self):
        t=np.array([111,112,113,117,118],dtype=np.int64)
        p=path(5)
        p[3,1]+=v.A+1
        end=int(v.end_segments(t)[0])
        self.assertEqual(v.evaluate_row(p,t,0,end)[0][:2],(-1,"censure"))
        self.assertEqual(v.evaluate_row(p,t,1,end)[0][:2],(-1,"censure"))

    def test_lock(self):
        for t in [[v.LOCK-1,v.LOCK],[11,11],[10,9]]:
            with self.assertRaises(ValueError):
                v.validate(np.array(t,dtype=np.int64),path(2))

    def test_quarantine(self):
        a,b=v.CUTS[0]
        for d in (a-v.D-v.H,a-5,a,b,b+10,b+v.SPAN):
            self.assertEqual(v.fold(d),"purge")
        self.assertEqual(v.fold(b+v.SPAN+1),"evaluation")
        self.assertEqual(v.fold(v.TEST-20),"purge")
        self.assertEqual(v.fold(v.CAL+2),"purge")
        self.assertEqual(v.fold(v.LOCK-v.D-v.H),"purge")
        self.assertFalse(v.mask_instant(np.array([a,a+1,b,v.LOCK])).any())

    def test_causal_prefix(self):
        start=v.minute("2023-04-01")
        t=start+np.arange(1,v.SPAN+500,dtype=np.int64)
        p=path(len(t))
        a,x,_=v.candidates(t,p)
        p[v.SPAN:]+=40000
        b,z,_=v.candidates(t,p)
        self.assertEqual(a,b)
        np.testing.assert_array_equal(x[0],z[0])
        _,zz,_=v.candidates(t[:v.SPAN],p[:v.SPAN])
        np.testing.assert_array_equal(zz[0],z[0])

    def test_calibration_frozen(self):
        stages=np.array(["decouverte","calibration","calibration","evaluation"])
        f=np.array([0,1,0,1])
        prior,scores,n=v.forecast(f,np.array([0,1,0,0]),stages,2)
        prior2,scores2,n2=v.forecast(f,np.array([1,1,0,1]),stages,2)
        np.testing.assert_array_equal(scores,scores2)
        self.assertEqual(prior,0.5)
        np.testing.assert_array_equal(n,[1,1])

    def test_prototypes_frozen(self):
        x=np.random.default_rng(16).normal(size=(90,16))
        stages=np.array(["decouverte"]*60+["calibration"]*15+["evaluation"]*15)
        a,s,m=v.learn(x,stages)
        x[60:]+=3000
        b,ss,mm=v.learn(x,stages)
        np.testing.assert_array_equal(a[:60],b[:60])
        np.testing.assert_array_equal(m.cluster_centers_,mm.cluster_centers_)

    def test_last_minute(self):
        p=path(10)
        p[-1,1]+=v.A+1
        self.assertEqual(v.outcome(p,1,9)[:2],(0,"expiration"))
        self.assertEqual(v.outcome(p,1,10)[:2],(1,"cible"))

    def test_naive(self):
        rng=np.random.default_rng(13)
        for _ in range(90):
            p=path(15)
            p[:,1]+=rng.integers(0,v.A+300000,size=len(p))
            p[:,2]-=rng.integers(0,v.A+300000,size=len(p))
            for s in (1,-1):
                up,down=None,None
                for i,(o,h,l,c) in enumerate(p,1):
                    if max((h-p[0,0])*s,(l-p[0,0])*s)>v.A and up is None:up=i
                    if min((h-p[0,0])*s,(l-p[0,0])*s)<=-v.B and down is None:down=i
                self.assertEqual(v.outcome(p,s,15)[2:],(up,down))


if __name__=="__main__":
    unittest.main()
