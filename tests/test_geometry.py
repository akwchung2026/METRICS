import numpy as np
from metrics.kerr import ii,jj
from metrics.coordinates import transform,hyper_geometry
from metrics.einstein import tensor_coefficients
from metrics.variation import variation
from metrics.rw import local,templates,field_jets

def test_identity():
    a,m,w=.95,2,.71-.04j
    rng=np.random.default_rng(6)
    r=np.array([1.39,2.45,7.3,18.])
    x=np.array([-.82,.1,.4])
    t=np.tile(np.arccos(x),len(r))
    R=np.repeat(r,len(x))
    coef=tensor_coefficients(*hyper_geometry(a,R,t))
    T=templates(a,r,x,m,3,1)
    dr=rng.normal(size=(3,len(R),18))+1j*rng.normal(size=(3,len(R),18))
    L=sum(np.einsum('pkj,pj->pk',B,v) for B,v in zip(local(coef,T,m,w),dr))
    jets=field_jets(a,m,w,T,dr)
    for chart in ('ingoing','bl'):
        v=transform(a,R,'tau',chart,*jets)
        C,E,psi,_=variation(a,m,w,R,t,*v,bl=chart=='bl')
        Et=transform(a,R,chart,'tau',E,0*v[1],0*v[2])[0]
        error=np.max(abs(Et[:,ii,jj]-L)/np.maximum(1,abs(L)))
        print(chart,'tensor agreement',error)
        assert error<2e-9
        for j,k in zip(jets,transform(a,R,chart,'tau',*v)):
            assert np.linalg.norm(j-k)/np.linalg.norm(j)<5e-11

if __name__=='__main__':
    test_identity()
