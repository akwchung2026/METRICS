"""Inspect checkpoints without recomputing eigenpairs. All report tables use this path."""
import csv
from pathlib import Path
import argparse
import numpy as np
from metrics import load,save,evaluate,jets,normalized_psi
from metrics import teukolsky as cf
from metrics.coordinates import horizons
from metrics.diagnostics import residuals
from metrics.harmonic import harmonic

ROOT=Path(__file__).resolve().parent

def rows(path,data):
    names=list(dict.fromkeys(k for row in data for k in row))
    with path.open("w",newline="") as f:
        d=csv.DictWriter(f,fieldnames=names)
        d.writeheader()
        d.writerows(data)

def pole_values(s):
    """RW Laurent coefficients at cos(theta)=1/4 from endpoint polynomial values."""
    v=s['c'].sum(axis=0)
    a,m=float(s['a']),int(s['m'])
    p=horizons(a)[0]
    f=np.zeros(6,complex)
    for (i,k),c in zip(s['labels'],v):
        f[i]+=c*harmonic(m,0,k,np.array([.25]))[0].item()
    return dict(abs_Bres=abs(f[1]),abs_Dres=abs(f[2]),abs_Khor=p*p*abs(f[3]))

def main(run,output):
    output.mkdir(exist_ok=True,parents=True)
    reference=load(run/'reference.npz')
    w0=complex(reference['w'])
    test=cf.normalized_psi(reference,4,.25).item()
    print('CF',w0,'abs(F)',abs(complex(reference['error'])),'psi(4,.25)',test)
    tab=[]
    samples=[]
    for par in range(2):
        path=ROOT/'validation'/f'm2p{par}_a950_N32K8.npz'
        harm=load(path)
        wh=complex(harm['w'])
        for state in [load(run/f'rw{par}.npz'),harm]:
            g=str(state['gauge'])
            w=complex(state['w'])
            if (float(state['a']),int(state['m']),int(state['N']),int(state['K']),int(state['par']))!=(.95,2,32,8,par):
                raise ValueError('Wrong benchmark checkpoint')
            s,_=residuals(state)
            d=dict(gauge=g,par=par,sector=['polar','axial'][par],
                   origin='direct' if g=='rw' else 'archived',a=float(state['a']),
                   n=0,ell=2,m=int(state['m']),Ny=int(state['N']),Nchi=2*int(state['K'])-1,
                   ell_max=17,Q=26,precision='double',steps=len(state['h']),
                   test_ny=38,test_nx=31,ymin=.01,ymax=.99,
                   wR=w.real,wI=w.imag,cfR=w0.real,cfI=w0.imag,
                   errR=abs(w.real/w0.real-1),errI=abs(w.imag/w0.imag-1),
                   dwCF=abs(w-w0),dwH=abs(w-wh),
                   errHR=abs(w.real/wh.real-1),errHI=abs(w.imag/wh.imag-1),**s)
            if g=='rw':
                sig=state['singular'] if 'singular' in state else np.load(run/f'sigma{par}.npy')
                d.update(kappa2=sig[0]/sig[-1],**pole_values(state))
            tab.append(d)
            v=evaluate(state,3,0,'ingoing',True)['psi'].item()
            norm=normalized_psi(state,4,.25).item()
            other=normalized_psi(state,4,.25,chart='bl').item()
            samples.append(dict(gauge=g,par=par,anchorR=v.real,anchorI=v.imag,
                                testR=norm.real,testI=norm.imag,chartdiff=abs(norm-other),
                                relativeCF=abs(norm/test-1)))
            h,t,u=jets(state,3,0,'tau',physical=True)
            save(output/f'{g}{par}_event.npz',dict(h=h,dh=t,ddh=u,psi=v,chart='tau',r=3.,x=0.,w=w))
            print(g,par,w,'|dw|',d['dwCF'],'E',d['E_rel'],'peak',d['max_local'],
                  'point check',samples[-1]['relativeCF'])
    rows(output/'benchmark.csv',tab)
    rows(output/'smoke.csv',samples)
    rows(output/'reference_point.csv',[dict(wR=w0.real,wI=w0.imag,testR=test.real,testI=test.imag)])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,default=ROOT/'validation')
    p.add_argument('--output',type=Path,default=ROOT/'audit')
    a=p.parse_args()
    main(a.run,a.output)
