"""Square direct metric pencil. No reference QNM data enter this module."""
from .kerr import *
from scipy.linalg import lu_factor,lu_solve
from scipy.special import roots_legendre
from math import factorial as fac
from numpy.polynomial import chebyshev as ch

def harmonic(m,s,k,x):
    """Real angular factor, unit integral over dx. No Condon-Shortley sign.
    Returns the function and its first two theta derivatives.
    """
    A=m+s;B=m-s; assert A>=0 and B>=0
    # Jacobi recurrence and derivatives
    def J(n,a,b):
        if n<0:return x*0
        p=x*0+1
        if n==0:return p
        q=(a-b+(a+b+2)*x)/2
        for j in range(2,n+1):
            u=2*j+a+b
            p,q=q,((u-1)*(u*(u-2)*x+a*a-b*b)*q-2*(j+a-1)*(j+b-1)*u*p)/(2*j*(j+a+b)*(u-2))
        return q
    P=J(k,A,B);d=(k+A+B+1)/2*J(k-1,A+1,B+1)
    dd=(k+A+B+1)*(k+A+B+2)/4*J(k-2,A+2,B+2)
    h=np.sqrt((1-x)**A*(1+x)**B*(2*k+A+B+1)*float(fac(k)*fac(k+A+B)/(2**(A+B+1)*fac(k+A)*fac(k+B))))
    f=-A/2/(1-x)+B/2/(1+x)
    fp=-A/2/(1-x)**2-B/2/(1+x)**2
    return h*P,-h*np.sqrt(1-x*x)*(f*P+d),h*((1-x*x)*((fp+f*f)*P+2*f*d+dd)-x*(f*P+d))
def angular(m,K,x,par):
    """Map modal coefficients to the 10 frame components and theta derivatives."""
    cd=np.result_type(x,1j)
    Z=np.eye(4,dtype=cd)
    Z[2:,2:]=np.array([[1,-1j],[1,1j]])/np.sqrt(x.dtype.type(2))
    # h_{+}=h_theta+i h_phi, up to sqrt(2). real-frame reconstruction
    R=es('iu,jv,ijb->uvb',Z,Z,U)[ii,jj]
    L=[]; labels=[]
    for i,j in [(0,0),(0,1),(1,1),(2,3),(0,2),(1,2),(2,2)]:
        s=int(i==2)+int(j==2)-int(j==3)
        for k in (range(par,2*K,2) if s==0 else range(2*K)):
            P=np.array(harmonic(m,s,k,x))[:,:,None]*R[:,pairs.index((i,j))]
            if s:
                neg=(i if i<2 else 3,3)
                P+=(-1)**(k+s+par)*np.array(harmonic(m,-s,k,x))[:,:,None]*R[:,pairs.index(neg)]
                P/=np.sqrt(x.dtype.type(2))
            L.append(P/np.sqrt(x.dtype.type(2 if i!=j else 1)));labels.append((i,j,k))
    return np.stack(L,axis=-1),labels
def radial(N,kind='gauss',dtype=np.float64):
    pi=np.arccos(dtype(-1))
    t=pi*((np.arange(N+1,dtype=dtype)+.5)/(N+1) if kind=='gauss' else (np.arange(N+1,dtype=dtype)+1)/(N+2))
    if kind=='horizon':
        t=2*pi*np.arange(N+1,dtype=dtype)/(2*N+1)
        weights=(-1)**np.arange(N+1)*np.cos(t/2)
        weights[0]/=2
    else:
        assert kind in ('gauss','second')
        weights=(-1)**np.arange(N+1)*np.sin(t)**(1 if kind=='gauss' else 2)
    z=np.cos(t); y=(1+z)/2
    d=weights[None,:]/weights[:,None]/(y[:,None]-y[None,:]+np.eye(N+1))
    d-=np.diag(d.sum(axis=1))
    return y,d,d@d
def covector(m,K,x,par):
    Z=np.eye(4,dtype=complex)
    Z[2:,2:]=np.array([[1,-1j],[1,1j]])/np.sqrt(2)
    L=[]; labels=[]
    for i in range(3):
        for k in (range(par,2*K,2) if i<2 else range(2*K)):
            P=np.array(harmonic(m,int(i==2),k,x))[:,:,None]*Z[i]
            if i==2:
                P+=(-1)**(k+1+par)*np.array(harmonic(m,-1,k,x))[:,:,None]*Z[3]
                P/=np.sqrt(2)
            L.append(P);labels.append((i,k))
    return np.stack(L,axis=-1),labels
def operator(a,m,N,K,par=0,kind='gauss',offset=0,ext=False,Q=None,raw=False,vector=False):
    """D(w) = diag(C)*d_yy + (B0+w*B1)*d_y + (A0+w*A1+w^2*A2)."""
    fp=np.longdouble if ext else np.float64
    a=fp(str(a));rp=1+np.sqrt(1-a*a)
    y,d,dd=radial(N,kind,fp)
    if Q is None: Q=max(20,2*K+10)
    x,wt=roots_legendre(Q);x=x.astype(fp)
    if ext:
        for _ in range(3):
            p=x*0+1;q=x
            for j in range(2,Q+1):p,q=q,((2*j-1)*x*q-(j-1)*p)/j
            dp=Q*(p-x*q)/(1-x*x)
            x-=q/dp
        wt=2/(1-x*x)/(dp*dp)
    nf=4 if vector else 10
    (V,T,TT),labels=(covector if vector else angular)(m,K,x,par)
    weight=1 if vector else np.where(ii==jj,1,2)[None,:,None]
    proj=(V.conj()*wt[:,None,None]*weight).reshape(Q*nf,-1).T
    r,t=np.meshgrid(rp/y,np.arccos(x),indexing='ij')
    B,F=blocks(a,r.ravel(),t.ravel(),vector)
    B=B.reshape(N+1,Q,4,nf,nf);F=F.reshape(N+1,Q,nf,nf)
    r=r[:,0];D=r*r-2*r+a*a;dy=-rp/r**2;ddy=-2*dy/r
    eye=np.eye(nf*K)
    def project(X):
        return proj@X.reshape(-1,Q*nf,nf*K)
    A=project((F+1j*m*B[:,:,3])@V+B[:,:,2]@T)
    A+=project(TT+(x/np.sqrt(1-x*x))[:,None,None]*T-(m*m/(1-x*x))[:,None,None]*V)
    Br=project(B[:,:,1]@V)
    Bv=project(B[:,:,0]@V)
    a2s=project((a*a*(1-x*x))[:,None,None]*V)
    def assemble(w):
        v,dv=radial_phase(r,a,w,offset)
        b=2*(r-1)-2j*w*(r*r+a*a)+2j*m*a
        if raw:
            c=D*(v*v+dv)+b*v-2j*w*r+2*a*w*m
        else:
            # Cancel r^2 and r before the floating-point evaluation.
            k=1j*w;H=offset*rp
            c=v*(-a*a/r+k*(4*a*a/r-8-H*D/r**2)+2j*m*a)+k*(4-H/r)-1+D*dv+2*a*w*m
        Z=A-1j*w*Bv+v[:,None,None]*Br+c[:,None,None]*eye-w*w*a2s
        Y=((2*D*v+b)*dy+D*ddy)[:,None,None]*eye+dy[:,None,None]*Br
        return Z,Y
    A0,B0=assemble(0);Ap,Bp=assemble(1);Am,Bm=assemble(-1)
    terms=[A0,(Ap-Am)*.5,(Ap+Am)*.5-A0,B0,(Bp-Bm)*.5,D*dy**2,d,dd]
    return Pencil(terms,labels,y,ext)
class Pencil:
    def __init__(self,terms,labels,y,ext):
        self.terms=terms
        self.labels=labels;self.y=y; self.size=len(y)*len(labels)
        self.ext=ext
    def blocks(self,w):
        A0,A1,A2,B0,B1,C,d,dd=self.terms
        return A0+w*(A1+w*A2),B0+w*B1,C,d,dd
    def matrix(self,w):
        A,B,C,d,dd=self.blocks(w)
        n,p=len(A),len(self.labels)
        Z=d[:,None,:,None]*B[:,:,None,:]
        Z[np.arange(n),:,np.arange(n),:]+=A
        for j in range(p):Z[:,j,:,j]+=C[:,None]*dd
        return np.ascontiguousarray(Z.reshape(n*p,n*p),dtype=complex)
    def apply(self,w,x,der=False):
        A,B,C,d,dd=self.blocks(w)
        v=x.reshape(len(A),-1)
        if der:
            A=self.terms[1]+(2*w)*self.terms[2]
            B=self.terms[4];C=0*C
        return (es('pij,pj->pi',A,v)+es('pij,pj->pi',B,d@v)+C[:,None]*(dd@v)).ravel()
    def initial(self):
        x=np.zeros((len(self.y),len(self.labels)),complex)
        x[:,self.labels.index((2,2,0))]=1
        return x.ravel()
def solve(p,w,x=None,tol=2e-13,maxit=18,freeze=1,verbose=False):
    """Bordered Newton. For freeze>1 reuse the equilibrated bordered LU for short chords."""
    dtype=np.clongdouble if p.ext else np.complex128
    x=np.array(p.initial() if x is None else x,dtype=dtype)
    w=dtype(w)
    pin=np.argmax(abs(x));x/=x[pin]
    hist=[]
    for it in range(maxit):
        f=p.apply(w,x)
        if it%freeze==0:
            A=p.matrix(w)
            A[:,pin]=p.apply(w,x,True)
            scale=1/np.max(np.abs(A),axis=1)
            A*=scale[:,None]
            LU=lu_factor(np.asfortranarray(A),overwrite_a=True,check_finite=False)
            del A
        dx=lu_solve(LU,np.asarray(-scale*f,complex),check_finite=False)
        dw=dx[pin];dx[pin]=0
        x+=dx;w+=dw
        hist.append((float(w.real),float(w.imag),float(abs(dw)),float(np.max(abs(dx))),float(np.max(abs(f*scale)))))
        if verbose:print(it,*['%.13g'%z for z in hist[-1]],flush=True)
        if not np.isfinite(w) or abs(w)>5:raise ValueError('lost branch')
        if it>0 and abs(dw)<tol and np.max(abs(dx))<max(tol*1e3,5e-13)*max(1,max(abs(x))):break
    return w,x.reshape(len(p.y),-1),np.array(hist)
def coefficients(x,kind='gauss'):
    N=len(x)-1; z=2*radial(N,kind)[0]-1
    return np.linalg.solve(ch.chebvander(z,N),np.array(x,complex))
def lift(p,c,oldlabels):
    x=np.zeros((len(p.y),len(p.labels)),complex)
    for j,label in enumerate(oldlabels):
        if label in p.labels:x[:,p.labels.index(label)]=ch.chebval(2*p.y-1,c[:,j])
    return x.ravel()
