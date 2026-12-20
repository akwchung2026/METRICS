"""Rectangular complex Newton for an analytic matrix function.
A pinned component is eliminated. Only the operator API depends on the pencil.
"""
import numpy as np
from scipy import linalg

def scaled_lsq(A,f,weights,rcond):
    B=np.asfortranarray(A)
    if A.flags.f_contiguous:
        B=A.copy(order='F')
    B*=weights[:,None]
    col=1/np.maximum(linalg.norm(B,axis=0),1e-290)
    B*=col
    z,_,rank,_=linalg.lstsq(B,-weights*f,cond=rcond,overwrite_a=True,lapack_driver='gelsy')
    if rank<B.shape[1]:
        raise np.linalg.LinAlgError(f'Rank {rank} of {B.shape[1]} at rcond={rcond:g}')
    return z*col,int(rank)

def solve_rect(p,w,pin,x=None,tol=1e-11,maxit=12,rcond=1e-13,verbose=False):
    """Cold start at fixed frequency, followed by pinned Newton iterations."""
    A=p.matrix(w)
    weights=1/np.maximum(abs(A).max(axis=1),1e-290)
    if x is None:
        v=A[:,pin].copy()
        A[:,pin]=0
        # Eliminate the pinned variable for the fixed-frequency start.
        y,rank=scaled_lsq(np.delete(A,pin,axis=1),v,weights,rcond)
        x=np.insert(y,pin,1.)
        if verbose:
            print('fixed frequency',w,'pin',pin,'rank',rank,'max coefficient',max(abs(x)),flush=True)
    else:
        x=np.asarray(x,complex).ravel().copy()
    if not np.all(np.isfinite(x)) or not max(abs(x))>0:
        raise ValueError('Missing or nonfinite eigenvector')
    pin=int(abs(x).argmax())
    x/=x[pin]
    del A
    hist=[]
    converged=False
    for it in range(maxit):
        f=p.apply(w,x)
        A=p.matrix(w)
        A[:,pin]=p.apply(w,x,True)
        dx,rank=scaled_lsq(A,f,weights,rcond)
        del A
        dw=dx[pin]
        dx[pin]=0
        x+=dx
        w+=dw
        hist.append([float(w.real),float(w.imag),float(abs(dw)),float(max(abs(dx))),
                     float(max(abs(weights*f))),rank])
        if verbose:
            print(it+1,*['%.14g'%v for v in hist[-1]],flush=True)
        if not np.isfinite(w):
            raise ValueError('Nonfinite frequency')
        if abs(dw)<tol and max(abs(dx))<max(tol*1000,5e-13)*max(1,max(abs(x))):
            converged=True
            break
    return w,x.reshape(len(p.y),-1),np.array(hist),pin,weights,converged

def condition(p,w,x,pin,weights):
    """2-norm condition of the equilibrated, pinned final Newton matrix."""
    A=p.matrix(w)
    A[:,pin]=p.apply(w,x,True)
    A*=weights[:,None]
    A/=linalg.norm(A,axis=0)
    s=linalg.svdvals(A,overwrite_a=True)
    return s[0]/s[-1],s
