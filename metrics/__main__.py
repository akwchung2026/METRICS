"""Command line entry point for individual METRICS tasks."""
import argparse
import json
from pathlib import Path
import numpy as np
from . import Config,assemble,load,save,solve,export,follow
from . import teukolsky,diagnostics,fields

def read(path):
    kw=json.loads(Path(path).read_text())
    kw['guess']=complex(*kw['guess'])
    if kw.get('gauge')=='teukolsky':
        del kw['gauge']
        return kw
    return Config(**kw)

def new_path(path):
    if path is None:
        return
    if not str(path).endswith('.npz') or Path(path).exists():
        raise ValueError(f'Specify a new .npz path for {path}')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest='action',required=True)
    for key in ('solve','assemble','continue'):
        t=sub.add_parser(key)
        t.add_argument('config')
        t.add_argument('output')
        if key=='solve':
            t.add_argument('--blocks')
        if key=='continue':
            t.add_argument('--stop',required=True,type=float)
    t=sub.add_parser('check')
    t.add_argument('checkpoint')
    t.add_argument('--fields')
    t.add_argument('--ny',type=int,default=38)
    t.add_argument('--nx',type=int,default=31)
    t=sub.add_parser('point')
    t.add_argument('checkpoint')
    t.add_argument('--r',type=float,default=4.)
    t.add_argument('--x',type=float,default=.25)
    t.add_argument('--jets')
    t.add_argument('--chart',default='bl',choices=['tau','ingoing','bl'])
    q=cli.parse_args()
    if q.action=='check':
        new_path(q.fields)
        summary,grid=diagnostics.residuals(load(q.checkpoint),q.ny,q.nx)
        if q.fields:
            save(q.fields,grid)
        print(json.dumps(summary,indent=2))
        return
    if q.action=='point':
        s=load(q.checkpoint)
        ref=str(s['gauge'])=='teukolsky'
        if q.jets:
            new_path(q.jets)
            if ref:
                cli.error('Metric jets require a metric checkpoint')
            j=fields.jets(s,q.r,q.x,q.chart,physical=True)
            save(q.jets,dict(h=j[0],dh=j[1],ddh=j[2],r=q.r,x=q.x,chart=q.chart))
        f=teukolsky if ref else fields
        print('normalized psi',f.normalized_psi(s,q.r,q.x).item())
        return
    cfg=read(q.config)
    if q.action=='continue':
        if not isinstance(cfg,Config):
            cli.error('Use a metric configuration')
        for path,state in follow(cfg,q.stop,q.output,verbose=True):
            print(path,complex(state['w']),flush=True)
        return
    new_path(q.output)
    if q.action=='assemble':
        if not isinstance(cfg,Config):
            cli.error('Use a metric configuration')
        export(assemble(cfg),cfg,q.output)
        return
    new_path(q.blocks)
    if q.blocks and Path(q.blocks).resolve()==Path(q.output).resolve():
        cli.error('Use distinct filenames for the blocks and solution')
    if isinstance(cfg,Config):
        s=solve(cfg,verbose=True,export_path=q.blocks)
    else:
        if q.blocks:
            cli.error('No metric blocks in reference solve')
        s=teukolsky.solve_cf(**cfg)
    save(q.output,s)
    print('candidate',complex(s['w']))
    if not bool(s.get('converged',True)):
        raise SystemExit('Step tolerances were not met. Inspect the saved candidate.')

if __name__=='__main__':
    main()
