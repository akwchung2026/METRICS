"""Kerr slicing, radial map and coordinate jets. M=1, subextremal exterior."""
import numpy as np
from . import kerr

def horizons(a):
    if not abs(a)<1:
        raise ValueError("Subextremal spin required")
    b=np.sqrt(1-a*a)
    return 1+b,1-b

def compact(a,r):
    return horizons(a)[0]/np.asarray(r)

def locations(a,y):
    return horizons(a)[0]/np.asarray(y)

def shifts(a,r):
    """Return r_star, azimuthal shift J and F defining tau=v-F."""
    p,n=horizons(a)
    zlog=np.log((r-p)/(r-n))
    return (r+2*np.log(r-n)+2*p/(p-n)*zlog,a/(p-n)*zlog,2*r+4*np.log(r))

def phase(a,m,w,r,t_bl=0,phi_bl=0):
    star,j,f=shifts(a,r)
    return np.exp(-1j*w*(t_bl+star-f)+1j*m*(phi_bl+j))

def height(r):
    """F', F'', F''' in the working ingoing chart."""
    return 2+4/r,-4/r**2,8/r**3

def rational_jets(r,a,c):
    """c/Delta and its first two r derivatives for constant c."""
    p,n=horizons(a)
    v=c/((r-p)*(r-n))
    b=1/(r-p)+1/(r-n)
    return v,-b*v,(b*b+(r-p)**-2+(r-n)**-2)*v

def slopes(a,r,chart):
    """Jets of radial column additions in d(tau,phi_in)/d(chart)."""
    z=(0*r,)*3
    if chart=='tau':
        return z,z
    if chart=='ingoing':
        return tuple(-h for h in height(r)),z
    if chart!='bl':
        raise ValueError("chart must be tau, ingoing or bl")
    u,du,ddu=rational_jets(r,a,2)
    star=(1+r*u,u+r*du,2*du+r*ddu)
    return tuple(b-h for b,h in zip(star,height(r))),rational_jets(r,a,a)

def jacobians(a,r,source,target):
    """dx_source/dx_target and two r derivatives, same uncompactified r."""
    A,B=slopes(a,r,source)
    C,D=slopes(a,r,target)
    mats=np.zeros((3,len(r),4,4))
    mats[0]=np.eye(4)
    for k in range(3):
        mats[k,:,0,1]=C[k]-A[k]
        mats[k,:,3,1]=D[k]-B[k]
    return mats

def transform(a,r,source,target,h,dh,ddh):
    """Transform full metric partial derivatives. A common scalar may be divided
    out of all three inputs after differentiation. Leading axis is point."""
    if source==target:
        return h,dh,ddh
    J,B,C=jacobians(a,r,source,target)
    def pull(X,A=J,D=J):
        return A.swapaxes(-2,-1)@X@D
    jj=np.einsum('pui,puab->piab',J,dh)
    kk=np.einsum('pui,pvj,puvab->pijab',J,J,ddh,optimize=True)
    kk[:,1,1]+=np.einsum('pu,puab->pab',B[:,:,1],dh)
    first=pull(jj,J[:,None],J[:,None])
    first[:,1]+=pull(h,B)+pull(h,D=B)
    second=pull(kk,J[:,None,None],J[:,None,None])
    cross=pull(jj,B[:,None],J[:,None])+pull(jj,J[:,None],B[:,None])
    second[:,1]+=cross
    second[:,:,1]+=cross
    second[:,1,1]+=pull(h,C)+pull(h,D=C)+2*pull(h,B,B)
    return pull(h),first,second

def hyper_geometry(a,r,t):
    """Background g, g^-1, Gamma, dGamma in (tau,r,theta,phi_in)."""
    g,I,_,G,dG=kerr.geometry(a,r,t)
    J,B,C=jacobians(a,r,'ingoing','tau')
    K,L,_=jacobians(a,r,'tau','ingoing')
    def eins(s,*args):
        return np.einsum(s,*args,optimize=True)
    def pull(G,A=J,D=J):
        return eins('pabj,pbi,pjk->paik',G,A,D)
    q=pull(G)
    q[:,:,1,1]+=B[:,:,1]
    d=np.zeros_like(dG)
    for u in (1,2):
        dq=pull(dG[:,u])
        if u==1:
            dq+=pull(G,B)+pull(G,D=B)
            dq[:,:,1,1]+=C[:,:,1]
            d[:,u]+=eins('pab,pbij->paij',L,q)
        d[:,u]+=eins('pab,pbij->paij',K,dq)
    return (J.transpose(0,2,1)@g@J,K@I@K.transpose(0,2,1),
            eins('pab,pbij->paij',K,q),d)
