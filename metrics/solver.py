"""Configuration, direct metric solves, projection and checkpoint IO."""
from dataclasses import dataclass,asdict
import json
from pathlib import Path
import numpy as np
from . import harmonic,rw,newton

@dataclass(frozen=True)
class Config:
    gauge: str
    a: float
    guess: complex
    n: int=0
    ell: int=2
    m: int=2
    parity: str='polar'
    Ny: int=32
    Nchi: int=15
    precision: str='double'
    tol: float=2.e-12
    maxit: int=12
    step: float=.01
    kind: str='gauss'
    Q: int|None=None
    rcond: float=1.e-13
    initial: str|None=None
    svd: bool=False

    def __post_init__(self):
        if self.gauge not in ('rw','harmonic'):
            raise ValueError('Select rw or harmonic')
        if self.parity not in ('even','odd','polar','axial'):
            raise ValueError('Specify parity as even/odd or polar/axial')
        if not all(isinstance(i,(int,np.integer)) for i in
                   (self.m,self.ell,self.n,self.Nchi,self.Ny,self.maxit)):
            raise TypeError('Integer mode, truncation and iteration labels required')
        if not (abs(self.a)<1 and 2<=self.m<=self.ell<=self.m+self.Nchi and self.n>=0):
            raise ValueError('Require |a|<1, n>=0 and 2<=m<=ell<=m+Nchi')
        if self.Nchi%2!=1 or self.Nchi<1 or self.Ny<2:
            raise ValueError('Use odd positive Nchi and Ny>=2')
        if self.Q is not None and (not isinstance(self.Q,int) or self.Q<=self.m+self.Nchi):
            raise ValueError('Use Q > ell_max')
        if self.kind not in ('gauss','second') and not (self.kind=='horizon' and self.gauge=='harmonic'):
            raise ValueError('Unsupported collocation rule')
        if self.precision!='double' and not (self.gauge=='harmonic' and self.precision=='mixed'):
            raise ValueError('Use double, or mixed for harmonic')
        if self.maxit<1 or not (self.tol>0 and self.step>0 and 0<self.rcond<1 and np.isfinite(self.guess)):
            raise ValueError('Invalid solve controls')

    @property
    def par(self):
        if self.parity in ('even','odd'):
            return int(self.parity=='odd')
        return (self.ell-self.m)%2 ^ int(self.parity=='axial')

    @property
    def K(self):
        return (self.Nchi+1)//2

    @property
    def quadrature(self):
        return self.Q or max(20,2*self.K+10,self.m+self.Nchi+1)

    def json(self):
        return json.dumps(dict(asdict(self),guess=[self.guess.real,self.guess.imag]),indent=2)

def load(path):
    """Read an NPZ with no Python object deserialization. Old tensor states are accepted."""
    with np.load(path,allow_pickle=False) as f:
        s=dict(f)
    if 'gauge' not in s:
        if 'offset' not in s or 'c' not in s:
            raise ValueError('Unrecognized checkpoint')
        s['gauge']=np.asarray('harmonic')
    return s

def save(path,state):
    path=Path(path)
    if path.suffix!='.npz':
        raise ValueError('Use a .npz filename')
    path.parent.mkdir(exist_ok=True,parents=True)
    if any(np.asarray(v).dtype.hasobject for v in state.values()):
        raise ValueError('No pickle fields allowed')
    with path.open('wb') as f:
        np.savez(f,**state)

def assemble(cfg):
    opt=(cfg.a,cfg.m,cfg.Ny,cfg.K,cfg.par,cfg.kind)
    if cfg.gauge=='harmonic':
        return harmonic.operator(*opt,ext=cfg.precision=='mixed',Q=cfg.quadrature)
    return rw.operator(*opt,Q=cfg.quadrature)

def export(p,cfg,path):
    """Save local blocks and differentiation matrices without dense linearization."""
    keys='A0 A1 A2 B0 B1 C Dy Dyy'.split()
    save(path,dict(zip(keys,p.terms),y=p.y,labels=p.labels,
                   rowlabels=getattr(p,'rowlabels',p.labels),config=cfg.json()))

def transfer(cfg,p,state):
    """Lift spectral data to p at fixed compact y, retaining common angular labels."""
    if (str(state.get('gauge','harmonic'))!=cfg.gauge or int(state['par'])!=cfg.par
            or int(state['m'])!=cfg.m):
        raise ValueError('Gauge, m and reflection sector must match')
    labels=list(map(tuple,state['labels']))
    y=harmonic.lift(p,state['c'],labels).reshape(len(p.y),-1)
    if float(state.get('offset',0))!=0:
        y*=np.exp(1j*complex(state['w'])*float(state['offset'])*p.y[:,None])
    if not np.isfinite(y).all() or not np.any(y):
        raise ValueError('No finite common seed')
    return y.ravel()

def solve(cfg,initial=None,verbose=False,export_path=None):
    """Solve one candidate. Check 'converged', off-grid residuals and mode identity.
    initial is a state or a flat vector on the target nodal radial grid.
    """
    p=assemble(cfg)
    if export_path is not None:
        export(p,cfg,export_path)
    if initial is None and cfg.initial:
        initial=load(cfg.initial)
    if initial is None:
        x=None
    elif isinstance(initial,np.ndarray):
        x=initial.ravel()
        if not (len(x)==p.size and np.all(np.isfinite(x)) and np.any(x)):
            raise ValueError('Invalid nodal seed')
    else:
        x=transfer(cfg,p,initial)
    k=cfg.ell-cfg.m
    extra={}
    if cfg.gauge=='rw':
        j=(4 if cfg.par^(k%2) else 0,k)
        cold=int(np.argmin(abs(p.y-.5)))*len(p.labels)+p.labels.index(j)
        w,z,h,pin,b,ok=newton.solve_rect(p,cfg.guess,cold,x,cfg.tol,cfg.maxit,cfg.rcond,verbose)
        extra.update(pin=pin,weights=b,cold_pin=cold,
                     weighted_defect=max(abs(b*p.apply(w,z))))
        if cfg.svd:
            cond,sig=newton.condition(p,w,z,pin,b)
            extra.update(cond=cond,singular=sig)
    else:
        if x is None:
            x=np.zeros((len(p.y),len(p.labels)),complex)
            x[:,p.labels.index((2,2,k))]=1.
            x=x.ravel()
        w,z,h=harmonic.solve(p,cfg.guess,x,cfg.tol,cfg.maxit,verbose=verbose)
        ok=(len(h)>1 and h[-1,2]<cfg.tol and
            h[-1,3]<max(cfg.tol*1.e3,5.e-13)*max(1,abs(z).max()))
        extra.update(pin=int(abs(x).argmax()),offset=0,ext=bool(p.ext),
                     raw=False,relative_pencil_defect=max(abs(p.apply(w,z)))/abs(z).max())
    out=dict(gauge=cfg.gauge,a=cfg.a,m=cfg.m,n=cfg.n,ell=cfg.ell,par=cfg.par,
             guess=complex(cfg.guess),w=complex(w),N=cfg.Ny,K=cfg.K,
             Ny=cfg.Ny,Nchi=cfg.Nchi,Q=cfg.quadrature,kind=cfg.kind,precision=cfg.precision,
             labels=p.labels,c=harmonic.coefficients(z,cfg.kind),h=h,converged=ok,
             config=cfg.json(),**extra)
    return {k:np.asarray(v) for k,v in out.items()}
