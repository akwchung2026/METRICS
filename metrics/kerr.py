"""Analytic metric jets in ingoing Kerr coordinates. Signature -+++, M=1.
Point arrays lead. Coordinate order v,r,theta,phi. Optional Boyer-Lindquist.
"""
from functools import lru_cache
import numpy as np
import sympy as sp
from itertools import combinations_with_replacement
from numpy import einsum as es
pairs=list(combinations_with_replacement(range(4),2))
U=np.zeros((4,4,10))
for k,(i,j) in enumerate(pairs): U[i,j,k]=U[j,i,k]=1
ii,jj=np.array(pairs).T
@lru_cache(None)
def jets(bl):
    r,t,a=sp.symbols('r theta a',real=True)
    s=sp.sin(t)
    S=r*r+a*a*sp.cos(t)**2
    h=2*r/S
    D=r*r-2*r+a*a
    g={(0,0):h-1,(0,3):-a*h*s**2,(2,2):S,(3,3):(r*r+a*a+a*a*h*s*s)*s*s}
    if bl:g[1,1]=S/D
    else:g[0,1]=sp.S.One;g[1,3]=-a*s*s
    L={}
    for (i,j),f in g.items():
        for p in [(),(1,),(2,),(1,1),(1,2),(2,2)]:
            L[p+(i,j)]=sp.diff(f,*[(r,t)[k-1] for k in p]) if p else f
    return list(L),sp.lambdify((r,t,a),list(L.values()),'numpy',cse=True)
def connection(gi,d):
    return es('...ij,...jkl->...ikl',gi,(d.swapaxes(-3,-2)+d.transpose(0,2,3,1)-d)*.5)
def geometry(a,r,t,bl=False):
    # dg[p,u,i,j]=partial_u g_ij, dG[p,u,i,j,k]=partial_u Gamma^i_jk
    n=len(r)
    g,dg,ddg=[np.zeros((n,)+(4,)*k,dtype=r.dtype) for k in [2,3,4]]
    keys,F=jets(bl)
    for key,v in zip(keys,F(r,t,a)):
        i,j=key[-2:];p=key[:-2]
        for inds in (p,p[::-1]):
            buf=(g,dg,ddg)[len(p)]
            buf[(slice(None),)+inds+(i,j)]=buf[(slice(None),)+inds+(j,i)]=v
    # explicit inverse to support long-double arithmetic
    s=np.sin(t);S=g[:,2,2];D=r*r-2*r+a*a
    I=g*0
    I[:,1,1]=D;I[:,2,2]=1
    if bl:
        I[:,0,0]=-((r*r+a*a)**2/D-a*a*s*s)
        I[:,0,3]=I[:,3,0]=-2*a*r/D;I[:,3,3]=1/s**2-a*a/D
    else:
        I[:,0,0]=(a*s)**2;I[:,0,1]=I[:,1,0]=r*r+a*a
        I[:,0,3]=I[:,3,0]=I[:,1,3]=I[:,3,1]=a
        I[:,3,3]=1/s**2
    I/=S[:,None,None]
    G=connection(I,dg)
    dG=np.zeros_like(ddg)
    for u in (1,2):
        dG[:,u]=connection(I,ddg[:,u])-es('pij,pjkl->pikl',I@dg[:,u],G)
    return g,I,dg,G,dG
def riemann(G,dG):
    # R^i_jkl
    T=dG.transpose(0,2,4,1,3)+es('pikm,pmlj->pijkl',G,G)
    return T-T.swapaxes(3,4)
def measures(r,t):
    # h_ij(coordinate)=d_i d_j h_ij(frame).  L=partial log d.
    d=np.stack([r*0+1,r*0+1,r,r*np.sin(t)],axis=1)
    l=np.zeros((len(r),4,4),dtype=r.dtype)
    l[:,1,2:]=1/r[:,None];l[:,2,3]=1/np.tan(t)
    dl=np.zeros((len(r),4,4,4),dtype=r.dtype)
    dl[:,1,1,2:]=-1/r[:,None]**2;dl[:,2,2,3]=-1/np.sin(t)**2
    return d,l,dl
def representation(A):
    # A[p,...,i,j] acts on one covector. Lift to the symmetric product.
    C=es('p...ik,kjb->p...ijb',A,U)
    return (C+C.swapaxes(-3,-2))[...,ii,jj,:]
def blocks(a,r,t,vector=False):
    """Sigma times the covariant tensor wave operator, excluding scalar box.
    Returns B^nu partial_nu + F on the ten scaled covariant components.
    """
    g,I,dg,G,dG=geometry(a,r,t)
    S=g[:,2,2]; si=I*S[:,None,None]
    d,L,J=measures(r,t)
    b=G.transpose(0,2,3,1)*(d[:,None,None,:]/d[:,None,:,None])
    rep=(lambda t:t) if vector else representation
    A=rep(L[...,None]*np.eye(4)-b)
    B=es('pmn,pnij->pmij',si,A)
    F=es('pmik,pmkj->pij',B,A)-es('pm,pmij->pij',es('pij,pmij->pm',si,G),A)
    dB=es('puv,puvij->pij',si,dG.transpose(0,1,3,4,2))*(d[:,None,:]/d[:,:,None])
    dB+=es('puv,pvij,puij->pij',si,b,L[:,:,None,:]-L[:,:,:,None])
    F+=rep(es('puv,puvi->pi',si,J)[:,:,None]*np.eye(4)-dB)
    if vector:return 2*B,F
    # R_{i k j l} h^{k l}
    K=es('pikjl,pkb->pijbl',riemann(G,dG),I)
    K=es('pijbl,plc->pijbc',K,I)
    K=es('pdi,pijbc->pdjbc',g,K)
    dr=d[:,ii]*d[:,jj]
    F+=2*es('pabc,bcz->paz',K[:,ii,jj],U)*dr[:,None,:]/dr[:,:,None]*S[:,None,None]
    return 2*B,F
def radial_phase(r,a,w,offset=0):
    """Return log derivatives of exp(i*w*(2*r+4*log(r)+offset*rp/r))/r."""
    rp=1+np.sqrt(1-a*a)
    v=1j*w*(2+4/r-offset*rp/r**2)-1/r
    dv=1j*w*(-4/r**2+2*offset*rp/r**3)+1/r**2
    return v,dv
