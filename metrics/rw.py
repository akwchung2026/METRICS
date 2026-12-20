"""Six transformed RW amplitudes. Ten unreduced projected Einstein equations."""
import numpy as np
from scipy.special import roots_legendre
from .kerr import U,ii,jj,pairs,measures
from .coordinates import locations,hyper_geometry,rational_jets
from .asymptotics import times,rw_weights
from .harmonic import harmonic,angular,radial
from .pencil import Rectangular
from .einstein import tensor_coefficients,fourier

def modes(K,par):
    return [(i,k) for i in range(6) for k in range(par^(i>=4),2*K,2)]

orders=[(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]

def templates(a,r,x,m,K,par,weights=rw_weights):
    """Coordinate components in tau, with up to two r and theta derivatives.
    These templates contain weights and angular harmonics. The radial
    polynomial and both Killing phases are applied separately.
    """
    labels=modes(K,par)
    H=np.zeros((6,len(r),len(x),10,len(labels)),complex)
    w=weights(a,r)
    z=times(tuple(-v for v in rational_jets(r,a,a)),w[3])
    s=np.sqrt(1-x*x)
    for i in range(6):
        k=np.array([k for b,k in labels if i==b])
        L=(m+k)[:,None]
        P,d,dd=np.array([harmonic(m,0,int(j),x) for j in k]).transpose(1,0,2)
        def put(uv,f,g):
            j=pairs.index(uv)
            for n,(b,c) in enumerate(orders):
                H[n,:,:,j,i*K:(i+1)*K]+=f[b][:,None,None]*g[c].T[None,:,:]
        if i<3:
            put([(0,0),(0,1),(1,1)][i],w[i],(P,d,dd))
        elif i==3:
            put((2,2),w[i],(P,d,dd))
            S=(s*s*P,s*s*d+2*s*x*P,s*s*dd+4*s*x*d+2*(2*x*x-1)*P)
            put((3,3),w[i],S)
            put((1,3),z,S)
        else:
            G=L*(L+1)-m*m/s**2
            ddd=(1/s**2-G)*d-x/s*dd-2*m*m*x/s**3*P
            put((i-4,2),w[i],-1j*m/s*np.array([P,d-x/s*P,dd-2*x/s*d+(1+x*x)/s**2*P]))
            put((i-4,3),w[i],(s*d,s*dd+x*d,s*ddd+2*x*dd-s*d))
    return H.reshape(6,len(r)*len(x),10,-1)

def field_jets(a,m,w,H,dr):
    """Coordinate jets divided by exp(-i w tau + i m phi_in).
    dr contains values and first and second r derivatives, point by mode.
    """
    def dot(i,j=0):
        return np.einsum('pkl,pl->pk',H[i],dr[j])
    h=dot(0)
    freq=np.array([-1j*w,0,0,1j*m])
    f=freq[None,:,None]
    dh=np.zeros((len(h),4,10),complex)
    dh[:,1]=dot(1)+dot(0,1)
    dh[:,2]=dot(2)
    ddh=f[:,None]*dh[:,:,None]+f[:,:,None]*dh[:,None]+(f[:,None]*f[:,:,None])*h[:,None,None]
    dh+=f*h[:,None]
    ddh[:,1,1]=dot(3)+2*dot(1,1)+dot(0,2)
    ddh[:,1,2]=ddh[:,2,1]=dot(4)+dot(2,1)
    ddh[:,2,2]=dot(5)
    return tuple(np.einsum('p...k,ijk->p...ij',z,U) for z in (h,dh,ddh))

def local(coeff,H,m,w):
    """Blocks multiplying f, f_r, f_rr, before angular projection."""
    Z,R,T,RR,RT,TT=fourier(coeff,m,w)
    return (Z@H[0]+R@H[1]+T@H[2]+RR@H[3]+RT@H[4]+TT@H[5],
            R@H[0]+2*RR@H[1]+RT@H[2],RR@H[0])

def operator(a,m,N,K,par=0,kind='gauss',Q=None,weights=rw_weights,
             background=hyper_geometry):
    """Project the full Einstein tensor onto reflection-adapted tensor harmonics."""
    if kind not in ('gauss','second'):
        raise ValueError("RW requires interior nodes")
    y,d,dd=radial(N,kind)
    Q=Q or max(20,2*K+10)
    x,wt=roots_legendre(Q)
    (V,_,_),rowlabels=angular(m,K,x,par)
    test=(V.conj()*wt[:,None,None]*np.where(ii==jj,1,2)[None,:,None]).reshape(Q*10,-1).T
    r=locations(a,y)
    # Chunk the coefficient construction independently of the matrix dimensions.
    chunks=[]
    for i in range(0,len(y),6):
        Y=y[i:i+6]
        rs=r[i:i+6]
        R=np.repeat(rs,Q)
        t=np.tile(np.arccos(x),len(Y))
        coeff=tensor_coefficients(*background(a,R,t))
        H=templates(a,rs,x,m,K,par,weights)
        scale=measures(R,t)[0]
        scale=((1-np.repeat(Y,Q))**4/R)[:,None]/(scale[:,ii]*scale[:,jj])
        def project(B):
            return test@(B*scale[:,:,None]).reshape(len(Y),10*Q,-1)
        def sample(w):
            A,B,C=local(coeff,H,m,w)
            u=(-Y/rs)[:,None,None]
            L=project(C)
            return project(A),u*(project(B)-2*L/rs[:,None,None]),u*u*L
        A0,B0,C=sample(0)
        Ap,Bp,_=sample(1)
        Am,Bm,_=sample(-1)
        chunks.append([A0,(Ap-Am)/2,(Ap+Am)/2-A0,B0,(Bp-Bm)/2,C])
    terms=[np.concatenate(z) for z in zip(*chunks)]
    return Rectangular(terms+[d,dd],modes(K,par),rowlabels,y)
