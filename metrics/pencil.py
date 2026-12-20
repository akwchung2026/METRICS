"""Local radial blocks for rectangular analytic matrix functions."""
import numpy as np

class Rectangular:
    """Nodal radial, modal angular coefficients. Rows are tensor moments."""
    def __init__(self,terms,labels,rowlabels,y):
        self.terms,self.labels,self.rowlabels,self.y=terms,labels,rowlabels,y
        self.size=len(y)*len(labels)
    def blocks(self,w,der=False):
        A0,A1,A2,B0,B1,C,d,dd=self.terms
        if der:
            return A1+2*w*A2,B1,C*0,d,dd
        return A0+w*(A1+w*A2),B0+w*B1,C,d,dd
    def matrix(self,w):
        A,B,C,d,dd=self.blocks(w)
        n,k,p=A.shape
        Z=d[:,None,:,None]*B[:,:,None,:]+dd[:,None,:,None]*C[:,:,None,:]
        Z[np.arange(n),:,np.arange(n),:]+=A
        return np.ascontiguousarray(Z.reshape(n*k,n*p))
    def apply(self,w,x,der=False):
        A,B,C,d,dd=self.blocks(w,der)
        v=x.reshape(len(A),-1)
        def act(G,u):
            return np.einsum('pij,pj->pi',G,u)
        return (act(A,v)+act(B,d@v)+act(C,dd@v)).ravel()

class Factored(Rectangular):
    """Optional column factors for a local second-order pencil.
    factor(w,y,labels) returns ((f,f_y,f_yy),(f_w,f_yw,f_yyw)).
    Arrays have shape (number of nodes, number of angular columns).
    The callback supplies all frequency derivatives, including branch choices.
    This low-level adapter expects full A,B,C blocks of the rectangular format.
    A matching reconstruction of the physical field is the caller's responsibility.
    """
    def __init__(self,base,factor):
        self.base,self.factor=base,factor
        self.labels,self.rowlabels=base.labels,base.rowlabels
        self.y,self.size=base.y,base.size

    def blocks(self,w,der=False):
        A,B,C,d,dd=self.base.blocks(w)
        f,df=self.factor(w,self.y,self.labels)
        def combine(X,Y,Z,jets):
            v,u,t=(np.asarray(k)[:,None,:] for k in jets)
            return X*v+Y*u+Z*t,Y*v+2*Z*u,Z*v
        if der:
            terms1=combine(*self.base.blocks(w,True)[:3],f)
            terms2=combine(A,B,C,df)
            return (*(a+b for a,b in zip(terms1,terms2)),d,dd)
        return (*combine(A,B,C,f),d,dd)
