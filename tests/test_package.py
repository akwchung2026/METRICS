"""Regression without a QNM solve. Run python -m unittest discover -s tests -v."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre
from metrics import Config,assemble,load,save,transfer,export,evaluate,jets
from metrics import rw,harmonic,fields,diagnostics,teukolsky,newton
from metrics import coordinates as co
from metrics.asymptotics import original_ratio
from metrics.continuation import targets
from metrics.__main__ import read
from test_geometry import test_identity

root=Path(__file__).resolve().parents[1]
V=root/'validation'

class Geometry(unittest.TestCase):
    def test_ricci_against_riemann(self):
        test_identity()

    def test_phase_and_normal(self):
        a,m,w=.95,2,.68-.1j
        p,n=co.horizons(a)
        r=np.array([p+.01,2.,4.,10.,50.])
        old=np.exp(1j*w*r)*r**(2j*w)*(1-p/r)**(-1j*(2*p*w-m*a)/(p-n))
        np.testing.assert_allclose(old,co.phase(a,m,w,r)*original_ratio(a,m,w,r)[0],rtol=2e-12)
        g,I,_,_=co.hyper_geometry(a,r,np.ones_like(r))
        self.assertTrue(np.all(I[:,0,0]<0))
        np.testing.assert_allclose(g@I,np.broadcast_to(np.eye(4),g.shape),atol=1.e-12)

    def test_angular_normalization(self):
        x,w=roots_legendre(18)
        for parity in [0,1]:
            (A,_,_),labels=harmonic.angular(2,4,x,parity)
            wt=np.where(harmonic.ii==harmonic.jj,1,2)
            G=np.einsum('pij,pik,p,i->jk',A.conj(),A,w,wt)
            np.testing.assert_allclose(G,np.eye(40),atol=2.e-13)
            self.assertEqual(max(k for i,j,k in labels),7)
            self.assertEqual(len(rw.modes(4,parity)),24)

    def test_rw_gauge_and_derivatives(self):
        for par in [0,1]:
            s=load(V/f'rw{par}.npz')
            r,t=2.31,1.17
            def f(r,t):
                return [z[0,0] for z in jets(s,r,np.cos(t),'bl',True)]
            h,dh,ddh=f(r,t)
            self.assertAlmostEqual(abs(h[2,3]),0.)
            self.assertAlmostEqual(abs(h[3,3]-h[2,2]*np.sin(t)**2),0.)
            for i in [0,1]:
                div=dh[2,i,2]+h[i,2]/np.tan(t)+dh[3,i,3]/np.sin(t)**2
                self.assertLess(abs(div),1.e-11)
            for d in [1,2]:
                e=2.e-5
                u=f(r+e*(d==1),t+e*(d==2))
                v=f(r-e*(d==1),t-e*(d==2))
                for k,y in enumerate([dh[d],ddh[d]]):
                    np.testing.assert_allclose((u[k]-v[k])/(2*e),y,rtol=3.e-7,atol=1.e-7)
            x=.25
            p=co.horizons(.95)[0]
            b=fields.regular_amplitudes(s,1,x)[0,0]
            self.assertGreater(min(abs(b[1]),abs(b[2]),abs(b[3])),.01)
            # The transformed r-phi component contains the angular trace.
            t=np.arccos(x)
            H,T,_=[z[0,0] for z in jets(s,r,x,'tau')]
            div=T[2,1,2]+H[1,2]/np.tan(t)+T[3,1,3]/np.sin(t)**2
            self.assertLess(abs(div+2j*.95/(r*r-2*r+.95**2)*H[2,2]),1.e-11)

class Discretization(unittest.TestCase):
    def test_matrix_and_export(self):
        w=.71-.06j
        for g in ['rw','harmonic']:
            q=Config(g,.95,w,Ny=5,Nchi=3)
            p=assemble(q)
            x=np.arange(p.size)+.1j
            np.testing.assert_allclose(p.matrix(w)@x,p.apply(w,x),rtol=1.e-11,atol=1.e-9)
            np.testing.assert_allclose((p.apply(w+1,x)-p.apply(w-1,x))/2,p.apply(w,x,True),
                                       rtol=2.e-11,atol=1.e-9)
            with tempfile.TemporaryDirectory() as d:
                z=Path(d)/'b.npz'
                export(p,q,z)
                with np.load(z) as b:
                    np.testing.assert_array_equal(b['A2'],p.terms[2])

    def test_quadratic_before_projection(self):
        a,w=.95,.65-.12j
        r,x=np.array([2.,3.]),np.array([.4,-.1])
        H=rw.templates(a,r,x,2,2,0)
        g=co.hyper_geometry(a,np.repeat(r,2),np.tile(np.arccos(x),2))
        C=rw.tensor_coefficients(*g)
        A,B,D,E=[rw.local(C,H,2,z) for z in (0,1,-1,w)]
        for a,b,d,e in zip(A,B,D,E):
            np.testing.assert_allclose(a+w*(b-d)/2+w*w*((b+d)/2-a),e,atol=3.e-12)

    def test_transfer_and_labels(self):
        q=Config('rw',.93,.6-.12j,ell=3,n=1,parity='polar',Ny=10,Nchi=5)
        self.assertEqual(q.par,1)
        p=assemble(q)
        s=load(V/'rw1.npz')
        v=transfer(q,p,s).reshape(11,18)
        np.testing.assert_allclose(v[:,0],np.polynomial.chebyshev.chebval(2*p.y-1,s['c'][:,0]))
        with self.assertRaises(ValueError):
            transfer(q,p,load(V/'rw0.npz'))
        with self.assertRaises(ValueError):
            Config('rw',.95,.7,Nchi=8)
        np.testing.assert_allclose(list(targets(.91,.94,.02)),[.93,.94])
        np.testing.assert_allclose(list(targets(.94,.91,.02)),[.92,.91])

    def test_residual_factors(self):
        from metrics.pencil import Rectangular,Factored
        y,d,dd=harmonic.radial(6)
        A=np.ones((len(y),2,1))
        p=Rectangular([A,A,A,A,A,A,d,dd],[0],[0,1],y)
        def factor(w,y,labels):
            u=y[:,None]
            v=np.exp(w*u)
            return (v,w*v,w*w*v),(u*v,(1+w*u)*v,(2*w+w*w*u)*v)
        q=Factored(p,factor)
        w=.4+.1j
        z=np.ones_like(y)
        expected=(1+w+w*w+w*(1+w)+w*w)*np.exp(w*y)
        np.testing.assert_allclose(q.apply(w,z),np.repeat(expected,2),atol=1.e-11)
        e=1.e-5
        fd=(q.apply(w+e,z)-q.apply(w-e,z))/(2*e)
        np.testing.assert_allclose(q.apply(w,z,True),fd,rtol=1.e-8)
        np.testing.assert_allclose(q.matrix(w)@z,q.apply(w,z),atol=1.e-10)

    def test_inversion_identity(self):
        # Algebra only at a non-root. No overtone solve.
        a,m,w,N=.95,2,.62-.11j,60
        f0,A,_,_=teukolsky.minimal(w,a,m,N,10,2,0)
        f1,_,_,_=teukolsky.minimal(w,a,m,N,10,2,1)
        b0,_,_,c0,c1=teukolsky.recurrence(a,m,w,A+(a*w)**2-2*a*m*w)
        np.testing.assert_allclose(f1,b0*c1/(c0-f0)-b0*c1/c0,rtol=1.e-12)

    def test_newton_interface(self):
        # A synthetic rectangular affine system with one null state at w=2.
        class Synthetic:
            y=[.5]
            def matrix(self,w):
                return np.array([[1,-1],[w-2,0],[1,-1]],complex)
            def apply(self,w,x,der=False):
                return np.array([0,x.ravel()[0],0]) if der else self.matrix(w)@x.ravel()
        w,z,h,j,b,ok=newton.solve_rect(Synthetic(),1.8,0)
        self.assertTrue(ok)
        np.testing.assert_allclose([w,*z[0]],[2,1,1],atol=1.e-12)

class Checkpoints(unittest.TestCase):
    def test_baseline(self):
        hashes=json.loads((V/'baseline.json').read_text())
        def digest(s):
            return hashlib.sha256(s).hexdigest()
        src=Path(harmonic.__file__).read_bytes().replace(b'from .kerr import',b'from kerr import')
        self.assertEqual(digest(src),hashes['direct.py'])
        self.assertEqual(digest((Path(harmonic.__file__).parent/'kerr.py').read_bytes()),hashes['kerr.py'])
        for par in [0,1]:
            path=V/f'm2p{par}_a950_N32K8.npz'
            self.assertEqual(digest(path.read_bytes()),hashes['data/'+path.name])
            s=load(path)
            q=read(root/'examples'/('harmonic_'+['polar','axial'][par]+'.json'))
            p=assemble(q)
            z=transfer(q,p,s)
            rel=max(abs(p.apply(s['w'],z)))/max(abs(z))
            print('harmonic',par,'reloaded pencil defect',rel)
            self.assertLess(rel,5e-10)

    def test_delivered_states(self):
        ref=load(V/'reference.npz')
        self.assertLess(abs(ref['error']),1.e-10)
        target=teukolsky.normalized_psi(ref,4,.25).item()
        for par in [0,1]:
            for name in [f'rw{par}.npz',f'm2p{par}_a950_N32K8.npz']:
                s=load(V/name)
                self.assertLess(abs(s['w']-ref['w']),3.e-8)
                test=fields.normalized_psi(s,4,.25).item()
                self.assertLess(abs(test/target-1),2.e-6)
                if name.startswith('rw'):
                    q=read(root/'examples'/('rw_'+['polar','axial'][par]+'.json'))
                    p=assemble(q)
                    v=transfer(q,p,s)
                    norm=abs(s['weights']*p.apply(s['w'],v)).max()
                    print('rw',par,'reloaded scaled defect',norm)
                    self.assertLess(norm,1.e-8)
                    self.assertTrue(np.all(s['h'][:,-1]==p.size))
                with tempfile.TemporaryDirectory() as d:
                    path=Path(d)/'saved.npz'
                    save(path,s)
                    np.testing.assert_array_equal(load(path)['c'],s['c'])
                summary,_=diagnostics.residuals(s)
                self.assertLess(summary['E_rel'],2.e-5)
                if 'C_rel' in summary:
                    self.assertLess(summary['C_rel'],1.e-7)
