"""Independent spin -2 Teukolsky spectrum and separated fields, M = 1.
Angular Jacobi-Galerkin, radial Leaver series with a backward minimal solution.
No metric fields, eigenvalues or operators enter.
"""
from functools import lru_cache
import numpy as np
from scipy.special import eval_jacobi,roots_jacobi,gammaln
from scipy.optimize import root
s=-2
def pol(m,l,x):
    k=l-m; A=m+s;B=m-s
    h=0.5*(np.log(2*l+1)+gammaln(k+1)+gammaln(k+A+B+1)-
            (A+B+1)*np.log(2)-gammaln(k+A+1)-gammaln(k+B+1))
    return eval_jacobi(k,A,B,x)*np.exp(h)
@lru_cache(None)
def mats(m,count):
    x,wt=roots_jacobi(count+4,m+s,m-s)
    l=m+np.arange(count)
    H=np.array([pol(m,j,x) for j in l])
    return np.diag(l*(l+1)-s*(s+1)),(H*(wt*x))@H.T,(H*(wt*x*x))@H.T

def separation(m,c,count,ell):
    """Track the requested spherical branch to complex c by angular overlap."""
    L,X,Y=mats(m,count)
    k=ell-m
    if not (m>=2 and 0<=k<count):
        raise ValueError("Require 2 <= m <= ell < m + count")
    z=np.eye(count)[:,k]
    for q in np.linspace(0,c,max(2,int(np.ceil(abs(c)/.4))+1))[1:]:
        e,v=np.linalg.eig(L+2*s*q*X-q*q*Y)
        j=np.argmax(abs(z.conj()@v))
        z=v[:,j]
    return e[j],z/z[k]

def recurrence(a,m,w,lam):
    """Coefficients of z(1-z)^2 U'' + B U' + C U. B quadratic and C linear."""
    d=2*np.sqrt(1-a*a);p=1+d/2;n=1-d/2
    b=-1-2*s+2j*w;g=-s-1j*(2*p*w-m*a)/d
    B0=(s+1)+2*g;B1=-2+2*(1j*w*d+b-2*g);B2=2-(s+1)+2*(-b+g)
    def C(z):
        r=(p-n*z)/(1-z)
        A=z*(1-z)**2
        Dr=(s+1)*(1-z*z)-2*z*(1-z)
        F=1j*w*d/(1-z)**2+b/(1-z)+g/z
        G=2j*w*d/(1-z)**3+b/(1-z)**2-g/z**2
        K=(r*r+a*a)*w-a*m
        V=(K*K-2j*s*(r-1)*K)*(1-z)**2/(d*d*z)+4j*s*w*r-lam
        return A*(F*F+G)+Dr*F+V
    C0=2*C(.25)-C(.5);C1=4*(C(.5)-C(.25))
    return B0,B1,B2,C0,C1

def minimal(w,a,m,N,count,ell,n=0):
    """Nth truncation, n-th inversion. Return F_n, A, angular and radial vectors."""
    if not (abs(a)<1 and 0<=n<N):
        raise ValueError("Subextremal spin and 0 <= inversion < N required")
    A,V=separation(m,a*w,count,ell)
    b0,b1,b2,c0,c1=recurrence(a,m,w,A+(a*w)**2-2*a*m*w)
    j=np.arange(N+1)
    u=(j+1)*(j+b0)
    v=-2*j*(j-1)+j*b1+c0
    l=(j-1)*(j-2+b2)+c1
    rat=np.zeros(N+2,complex)
    for k in range(N,n,-1):
        rat[k]=-l[k]/(v[k]+u[k]*rat[k+1])
    rat[0]=1.
    left=v[0]
    for k in range(1,n+1):
        rat[k]=-left/u[k-1]
        left=v[k]-l[k]*u[k-1]/left
    return left+u[n]*rat[n+1],A,V,rat[:-1].cumprod()

def solve_cf(a,guess,ell=2,m=2,n=0,N=400,count=18,tol=2e-13,
             residual_tol=1.e-10,maxeval=120,precision='double',inversion=None):
    """Return a portable state. Inversion selects a continued fraction, not a root guarantee."""
    if precision!='double':
        raise ValueError("The reference solver uses double precision")
    if n<0 or tol<=0 or residual_tol<=0 or maxeval<1:
        raise ValueError("Invalid continued fraction controls")
    inv=n if inversion is None else inversion
    trace=[]
    def fn(x):
        w=complex(*x)
        v=minimal(w,a,m,N,count,ell,inv)[0]
        trace.append([*x,v.real,v.imag])
        return [v.real,v.imag]
    h=root(fn,[guess.real,guess.imag],tol=tol,options={'maxfev':maxeval})
    w=complex(*h.x)
    err,A,V,U=minimal(w,a,m,N,count,ell,inv)
    if not abs(err)<residual_tol or not np.all(np.isfinite(U)):
        raise ArithmeticError((h.message,w,err))
    return dict(a=a,w=w,guess=guess,ell=ell,m=m,n=n,inversion=inv,N=N,count=count,
                A=A,V=V,U=U,error=err,history=np.array(trace),precision=precision,
                status=h.message,root_success=bool(h.success),gauge="teukolsky")
    
def profile(sol,r,x):
    """Separated factors of psi/[P r^3 (Delta/r^2)^2]."""
    r,x=np.atleast_1d(r).astype(float),np.atleast_1d(x).astype(float)
    a,m,w,V,U=[sol[k] for k in ('a','m','w','V','U')]
    if np.any(abs(x)>=1) or np.any(r<=1+np.sqrt(1-a*a)):
        raise ValueError("Expected exterior points off the polar axis")
    b=np.sqrt(1-a*a);n=1-b;p=1+b
    z=(r-p)/(r-n)
    R=(1-n/r)**(-1+4j*w)*np.polynomial.polynomial.polyval(z,U)
    S=(1-x)**((m+s)/2)*(1+x)**((m-s)/2)*sum(v*pol(m,m+j,x) for j,v in enumerate(V))
    return R,S

def psi(sol,r,x,t_bl=0,phi_bl=0):
    """Physical Teukolsky variable in the same BL event convention as the metric."""
    from .coordinates import phase
    r=np.atleast_1d(r).astype(float)
    a=sol['a']
    R,S=profile(sol,r,x)
    P=phase(a,sol['m'],sol['w'],r,t_bl,phi_bl)
    return (R*P*r**3*(1-2/r+(a/r)**2)**2)[:,None]*S[None,:]

def normalized_psi(sol,r,x,t_bl=0,phi_bl=0,anchor=(3.,0.)):
    c=psi(sol,*anchor).item()
    if not np.isfinite(c) or c==0:
        raise ValueError("Choose a nonzero normalization")
    return psi(sol,r,x,t_bl,phi_bl)/c
