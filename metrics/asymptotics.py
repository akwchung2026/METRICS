"""Field-wise residual factors and their first two derivatives.
An external model may provide its own value and log derivatives at complex w.
Only the GR factors below are used by the supplied pencils.
"""
import numpy as np
from .coordinates import horizons

def times(f,g):
    x,y,z=f
    a,b,c=g
    return x*a,y*a+x*b,z*a+2*y*b+x*c

def from_log(value,dlog,ddlog):
    return value,dlog*value,(dlog*dlog+ddlog)*value

def power(r,p,b,h):
    """r^b (1-p/r)^(-h), with two r derivatives."""
    v=r**b/(1-p/r)**h
    return from_log(v,(b+h)/r-h/(r-p),-(b+h)/r**2+h/(r-p)**2)

def rw_weights(a,r):
    """A, B_tau, D_tau, K, P and Q_tau, in this order."""
    p=horizons(a)[0]
    return [power(r,p,b,h) for b,h in [(1,0),(-1,1),(-2,2),(2,0),(1,0),(0,1)]]

def original_ratio(a,m,w,r):
    """Kerr BL phase in the original factorization divided by the new BL phase."""
    p,n=horizons(a)
    k=2j*w-1j*(2*p*w-m*a)/(p-n)
    return power(r,n,0,-k)
