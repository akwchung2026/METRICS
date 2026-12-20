"""Off-grid validation independent of the reduced wave operator.
Rebuild partial derivatives in the coordinate basis, then vary the all-down
Riemann tensor. No reduced equation is used to eliminate a second derivative.
"""
from .harmonic import angular
from .kerr import *
from numpy.polynomial import chebyshev as ch


def radial_jets(c,y,r):
    z=2*y-1;u=-2*y/r;v=-2*u/r
    f,df,ddf=[ch.chebval(z,ch.chebder(c,k)).T for k in (0,1,2)]
    return [f,u[:,None]*df,u[:,None]**2*ddf+v[:,None]*df]
def harmonic_jets(D,y,x):
    a,m,K,par,w,off=[D[k].item() for k in ['a','m','K','par','w','offset']]
    r=(1+np.sqrt(1-a*a))/y
    mats,labels=angular(m,K,x,par)
    assert np.array_equal(labels,D['labels'])
    C=radial_jets(D['c'],y,r)
    H={(j,k):es('rL,xnL->rxn',C[j],mats[k],optimize=True).reshape(-1,10) for j in range(3) for k in range(3-j)}
    v,dv=radial_phase(r,a,w,off)
    return H,v,dv,np.exp(1j*w*off*y)/r
def coord(H,r,t,v,dv,m,w):
    """Analytic phase and basis derivatives. Common radial multiplier removed."""
    d,L,J=measures(r,t)
    n=len(r)
    a=L[:,:,ii]+L[:,:,jj]+0j
    a[:,0]-=1j*w; a[:,3]+=1j*m;a[:,1]+=v[:,None]
    da=J[:,:,:,ii]+J[:,:,:,jj]+0j;da[:,1,1]+=dv[:,None]
    z=H[0,0]; dz=np.zeros((n,4,10),complex)
    dz[:,1]=H[1,0];dz[:,2]=H[0,1]
    ddz=da*z[:,None,None]+a[:,:,None]*a[:,None,:]*z[:,None,None]
    ddz+=a[:,:,None]*dz[:,None,:]+a[:,None,:]*dz[:,:,None]
    ddz[:,1,1]+=H[2,0];ddz[:,1,2]+=H[1,1];ddz[:,2,1]+=H[1,1];ddz[:,2,2]+=H[0,2]
    def unpack(h):
        return es('p...k,ijk->p...ij',h,U)*((d[:,None,:]*d[:,:,None]).reshape((n,)+(1,)*(h.ndim-2)+(4,4)))
    return unpack(z),unpack(dz+a*z[:,None]),unpack(ddz)
def lower_riemann(G,dg,ddg,g):
    """All-down R_abcd via second partials and first-kind products."""
    H=es('pibc,pij,pjad->pabcd',G,g,G,optimize=True)
    H+=(ddg.transpose(0,3,1,2,4)+ddg.transpose(0,1,3,4,2))/2
    return H-H.swapaxes(3,4)
def variation(a,m,w,r,t,h,dh,ddh,bl=False):
    g,I,dg,G,dG=geometry(a,r,t,bl)
    # delta of first-kind connection, delta of second-kind connection
    dL=(dh.swapaxes(-3,-2)+dh.transpose(0,2,3,1)-dh)*.5
    dGam=es('pij,pjkl->pikl',I,dL-es('pij,pjkl->pikl',h,G))
    Q=es('pibc,piad->pabcd',dL,G)+es('pibc,piad->pabcd',G,dL)
    Q-=es('pibc,pij,pjad->pabcd',G,h,G,optimize=True)
    Q+=(ddh.transpose(0,3,1,2,4)+ddh.transpose(0,1,3,4,2))/2
    dR=Q-Q.swapaxes(3,4)
    Ric=es('pac,pabcd->pbd',I,dR)-es('pic,pibcd->pbd',h@I,riemann(G,dG))
    Ein=Ric-.5*g*es('pij,pij->p',Ric,I)[:,None,None]
    C=es('pij,pjkl,pkl->pi',g,dGam,I,optimize=True)
    # Kinnersley tetrad. In ingoing coordinates n^v=n^phi=0.
    S=r*r+a*a*np.cos(t)**2;Delta=r*r-2*r+a*a;u=r-1j*a*np.cos(t)
    mb=np.stack([-1j*a*np.sin(t),r*0,r*0+1,-1j/np.sin(t)],axis=1)/(np.sqrt(2)*u[:,None])
    nv=np.stack([(r*r+a*a)*bl,-Delta,r*0,0*r+a*bl],axis=1)/(2*S[:,None])
    psi=-es('pabcd,pa,pb,pc,pd->p',dR,nv,mb,nv,mb,optimize=True)
    return C,Ein,psi,I
