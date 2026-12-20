"""Exterior tensor grids. All differentiated quantities include phase derivatives.
Time and azimuth arguments always denote BL event labels.
"""
import numpy as np
from . import rw,variation
from .coordinates import compact,horizons,phase,transform
from .kerr import measures,U,es
from .harmonic import angular,ch

def grid(a,r,x):
    r=np.atleast_1d(r).astype(float)
    x=np.atleast_1d(x).astype(float)
    if (r.ndim!=1 or x.ndim!=1 or not len(r)*len(x) or
        not np.all((r>horizons(a)[0])&np.isfinite(r)) or not np.all(abs(x)<1)):
        raise ValueError("Use 1D exterior r and -1 < cos(theta) < 1")
    return r,x,np.repeat(r,len(x)),np.tile(np.arccos(x),len(r))

def jets(state,r,x,chart='tau',physical=False,t_bl=0,phi_bl=0):
    """h, partial h and partial^2 h. Derivative indices precede tensor indices.
    Returns (nr,nx,...). Default is divided by the common P AFTER derivatives.
    Use chart='bl' or 'ingoing' to change both components and partials.
    """
    a,m,w=float(state['a']),int(state['m']),complex(state['w'])
    r,x,R,t=grid(a,r,x)
    y=compact(a,r)
    g=str(state.get('gauge','harmonic'))
    if g=='rw':
        src='tau'
        K,par=int(state['K']),int(state['par'])
        if not np.array_equal(state['labels'],rw.modes(K,par)):
            raise ValueError('Inconsistent RW mode ordering')
        H=rw.templates(a,r,x,m,K,par)
        dr=[np.repeat(q,len(x),axis=0) for q in variation.radial_jets(state['c'],y,r)]
        out=rw.field_jets(a,m,w,H,dr)
    elif g=='harmonic':
        src='ingoing'
        H,v,dv,b=variation.harmonic_jets(state,y,x)
        out=variation.coord(H,R,t,np.repeat(v,len(x)),np.repeat(dv,len(x)),m,w)
        out=[z*np.repeat(b,len(x)).reshape((len(R),)+(1,)*(z.ndim-1)) for z in out]
    else:
        raise ValueError('A metric state is required')
    out=transform(a,R,src,chart,*out)
    if physical:
        P=phase(a,m,w,R,t_bl,phi_bl)
        out=[z*P.reshape((len(R),)+(1,)*(z.ndim-1)) for z in out]
    return tuple(z.reshape(len(r),len(x),*z.shape[1:]) for z in out)

def evaluate(state,r,x,chart='ingoing',physical=False,t_bl=0,phi_bl=0):
    """Metric, harmonic constraint, full Einstein tensor, trace, delta psi4 and psi.
    Curvature uses the background Kinnersley tetrad. Choose ingoing or bl.
    For large grids process batches of radii to limit temporary storage.
    """
    if chart not in ('ingoing','bl'):
        raise ValueError("Use ingoing or bl for the curvature kernel")
    a,m,w=float(state['a']),int(state['m']),complex(state['w'])
    r,x,R,t=grid(a,r,x)
    h,dh,ddh=(z.reshape(len(R),*z.shape[2:]) for z in jets(state,r,x,chart,physical,t_bl,phi_bl))
    C,E,psi4,I=variation.variation(a,m,w,R,t,h,dh,ddh,chart=='bl')
    psi=(R-1j*a*np.cos(t))**4*psi4
    data=dict(h=h,C=C,E=E,trace=np.einsum('pij,pij->p',h,I),psi4=psi4,psi=psi)
    return {k:z.reshape(len(r),len(x),*z.shape[1:]) for k,z in data.items()}

def normalize(psi,anchor):
    if not np.isfinite(anchor) or abs(anchor)==0:
        raise ValueError("Use a finite, nonzero normalization point")
    return psi/anchor

def normalized_psi(state,r,x,t_bl=0,phi_bl=0,anchor=(3.,0.),chart='ingoing'):
    """Physical psi with psi(t=0,r0,cos(theta)=x0,phi=0)=1 for THIS solution."""
    k=evaluate(state,*anchor,chart=chart,physical=True)['psi'].item()
    return normalize(evaluate(state,r,x,chart,True,t_bl,phi_bl)['psi'],k)

def frames(a,r,x,fields):
    """Scaled covariant components used only to define diagnostic norms."""
    r,x,R,t=grid(a,r,x)
    d=measures(R,t)[0].reshape(len(r),len(x),4)
    def scale(z):
        return z/d[...,None,:]/d[...,:,None]
    return scale(fields['h']),scale(fields['E']),fields['C']/d

def harmonic_scaled(state,y,x,coordinate=False):
    """Evaluate r*h/P on a tensor grid of y=r+/r and x=cos(theta).
    P=exp[-iwv+im phi_in+iw(2r+4 log(r))]. Return order (y,x,4,4).
    By default use the regular angular scale d=(1,1,r,r*sin(theta)).
    coordinate=True instead returns h/P in the ingoing coordinate basis.
    The arbitrary complex mode normalization is the one in the checkpoint.
    """
    y=np.atleast_1d(y).astype(float);x=np.atleast_1d(x).astype(float)
    if np.any(abs(x)>=1) or np.any((y<0)|(y>1)):raise ValueError('Use -1<x<1 and 0<=y<=1')
    m,K,par,w,a,offset=[state[k].item() for k in ('m','K','par','w','a','offset')]
    V,labels=angular(m,K,x,par)
    assert np.array_equal(labels,state['labels'])
    A=ch.chebval(2*y-1,state['c']).T
    H=es('yl,xkl,ijk->yxij',A,V[0],U,optimize=True)*np.exp(1j*w*offset*y[:,None,None,None])
    if coordinate:
        if np.any(y==0):raise ValueError('Use scaled components at infinity')
        r=(1+np.sqrt(1-a*a))/y
        d=measures(np.repeat(r,len(x)),np.tile(np.arccos(x),len(y)))[0].reshape(len(y),len(x),4)
        H*=d[:,:,:,None]*d[:,:,None,:]/r[:,None,None,None]
    return H


def regular_amplitudes(state,y,x):
    """Return six RW scalar functions or ten ingoing harmonic frame amplitudes.
    Values at y=0 and 1 are polynomial limits. No singular weights are restored.
    """
    if str(state.get('gauge','harmonic'))=='harmonic':
        return harmonic_scaled(state,y,x)
    if str(state['gauge'])!='rw':
        raise ValueError("Expected metric checkpoint")
    y,x=np.atleast_1d(y).astype(float),np.atleast_1d(x).astype(float)
    if not np.all((0<=y)&(y<=1)) or not np.all(abs(x)<1):
        raise ValueError("Use 0<=y<=1 and -1<x<1")
    z=ch.chebval(2*y-1,state['c']).T
    f=np.zeros((len(y),len(x),6),complex)
    for j,(i,k) in enumerate(state['labels']):
        f[:,:,i]+=z[:,j,None]*rw.harmonic(int(state['m']),0,k,x)[0][None,:]
    return f

def reduced_psi(state,r,x):
    """Compare ONLY with the product of the separated regular reference factors."""
    a=float(state['a'])
    r=np.atleast_1d(r).astype(float)
    return evaluate(state,r,x)['psi']/(r**3*(1-2/r+(a/r)**2)**2)[:,None]
