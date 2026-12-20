"""Unreduced vacuum Einstein operator, assembled from second covariant derivatives.
This construction shares no field equation kernel with the all-down Riemann check.
"""
import numpy as np
from .kerr import ii,jj,U,representation

def tensor_coefficients(g,I,G,dG):
    """Return local coefficients of h, h_,a, h_,ab (unscaled coordinate components).
    Tensor components are packed in lexicographic upper-triangle order.
    """
    # A_mu h = -(Gamma^d_mu,i h_dj + Gamma^d_mu,j h_id)
    A=representation(-G.transpose(0,2,3,1))
    dA=representation(-dG.transpose(0,1,3,4,2))
    def es(s,*args):
        return np.einsum(s,*args,optimize=True)
    H=dA+A[:,:,None]@A[:,None,:]-es('pcab,pcij->pabij',G,A)
    # Ricci = 1/2 I^cd (nabla_c nabla_i h_jd + i <-> j
    #                         - nabla_c nabla_d h_ij - nabla_j nabla_i h_cd)
    M=np.eye(4)
    W=es('pad,jdt,ib->pijabt',I,U,M)
    W=(W+W.swapaxes(1,2))[:,ii,jj]
    W-=es('pab,kt->pkabt',I,np.eye(10))
    W-=es('pt,bk,ak->pkabt',es('pcd,cdt->pt',I,U),M[:,ii],M[:,jj])
    W*=.5
    # Trace reversal on the output indices.
    W-=.5*es('pk,pt,ptabj->pkabj',g[:,ii,jj],es('pcd,cdt->pt',I,U),W)
    C0=es('pkabt,pabtu->pku',W,H)
    C1=es('pkabt,patu->pkbu',W+W.swapaxes(2,3),A)-es('pkabt,pcab->pkct',W,G)
    return C0,C1,(W+W.swapaxes(2,3))*.5

def fourier(coeff,m,w):
    """Contract time and azimuthal partials, leaving r and theta jets."""
    C,B,T=coeff
    v=np.array([-1j*w,0,0,1j*m])
    Q=np.einsum('pkabt,b->pkat',T,v)
    return (C+np.einsum('pkat,a->pkt',B+Q,v),
            B[:,:,1]+2*Q[:,:,1],B[:,:,2]+2*Q[:,:,2],T[:,:,1,1],2*T[:,:,1,2],T[:,:,2,2])
