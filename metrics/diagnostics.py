"""Off-grid tensor residuals in ingoing coordinates. No equation or row weights."""
import numpy as np
from scipy.special import roots_legendre
from .coordinates import locations
from .fields import frames,evaluate
from .kerr import ii,jj

def residuals(state,ny=38,nx=31,limits=(.01,.99),chunk=8):
    """Return summary and full off-grid fields, with the common P removed.
    Norms are integrated in compact y,x. Neither invariant nor proper-volume norms.
    """
    lo,hi=limits
    if not 0<lo<hi<1 or chunk<1:
        raise ValueError("Use 0 < lo < hi < 1 and a positive batch size")
    z,wy=roots_legendre(ny)
    x,wx=roots_legendre(nx)
    y=(lo+hi)/2+(hi-lo)/2*z
    wy=wy*((hi-lo)/2)
    a=float(state['a'])
    r=locations(a,y)
    out=[]
    for i in range(0,len(y),chunk):
        rr=r[i:i+chunk]
        f=evaluate(state,rr,x)
        out.append((*frames(a,rr,x,f),f['trace']))
    h,E,C,tr=[np.concatenate(z) for z in zip(*out)]
    W=wy[:,None]*wx
    def sq(z):
        return np.sum(abs(z.reshape(ny,nx,-1))**2,axis=-1)
    def norm(z):
        return np.sqrt(np.sum(W*sq(z)))
    den=norm(h)
    ratio=np.sqrt(sq(E)/np.maximum(sq(h),np.finfo(float).tiny))
    i,j=np.unravel_index(np.argmax(ratio),ratio.shape)
    m=dict(h_norm=float(den),E_norm=float(norm(E)),E_rel=float(norm(E)/den),
           max_local=float(ratio[i,j]),y_at_max=float(y[i]),x_at_max=float(x[j]),
           max_abs_E=float(abs(E).max()))
    if str(state.get('gauge','harmonic'))=='harmonic':
        m.update(C_rel=float(norm(C)/den),trace_rel=float(norm(tr)/den))
        for k in range(4):
            m[f'C{k}']=float(norm(C[...,k])/den)
    for b,c in zip(ii,jj):
        m[f'E{b}{c}']=float(norm(E[...,b,c])/den)
    for name,J in [('outer',y<.1),('interior',(y>=.1)&(y<=.9)),('inner',y>.9)]:
        if np.any(J):
            m[f'E_{name}']=float(np.sqrt(np.sum((W*sq(E))[J])/np.sum((W*sq(h))[J])))
    return m,dict(y=y,x=x,wy=wy,wx=wx,h=h,E=E,C=C,trace=tr,local=ratio)

def fit(U,V,W):
    """Fit U = c V. Report residual relative to U after one global complex scaling."""
    w=np.broadcast_to(W,U.shape)
    c=np.sum(w*V.conj()*U)/np.sum(w*abs(V)**2)
    e=np.sqrt(np.sum(w*abs(U-c*V)**2)/np.sum(w*abs(U)**2))
    return c,e
def compare(U,V,wr,wx,R,S):
    # Reference projections into 1D cuts, without radius-dependent rescaling.
    def proj(X):
        return (X@(wx*S.conj()))/np.sum(wx*abs(S)**2),((wr*R.conj())@X)/np.sum(wr*abs(R)**2)
    r,s=proj(U); b,c=proj(V)
    q,d=fit(U,V,wr[:,None]*wx)
    return q,d,fit(r,b,wr)[1],fit(s,c,wx)[1]
