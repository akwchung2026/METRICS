"""Explicit user-triggered continuation, with no built-in spin ladder."""
from dataclasses import replace
from pathlib import Path
from .solver import solve,save,load

def targets(start,stop,step):
    if step<=0 or not abs(start)<1 or not abs(stop)<1:
        raise ValueError('Check spin range and positive step')
    direction=1 if stop>=start else -1
    while abs(stop-start)>1.e-14:
        new=start+direction*min(abs(stop-start),step)
        if new==start:
            raise ValueError("Step below floating-point resolution")
        start=stop if abs(stop-new)<1.e-14 else new
        yield start

def follow(cfg,stop,directory,seed=None,accept=None,verbose=False):
    """Yield (path,state) per point. A provided checkpoint skips the start solve.
    Use an accept(state,previous) callback to implement additional branch checks.
    Without it, every numerically converged candidate is passed to the next step.
    """
    directory=Path(directory)
    if seed is None and cfg.initial:
        seed=load(cfg.initial)
    if seed is not None and (abs(float(seed['a'])-cfg.a)>1e-13 or
            str(seed.get('gauge','harmonic'))!=cfg.gauge or int(seed['m'])!=cfg.m
            or int(seed['par'])!=cfg.par or not bool(seed.get('converged',True))):
        raise ValueError('Start the ladder at a compatible, converged checkpoint')
    a0,w0=None,None
    prev=seed
    if not abs(stop)<1:
        raise ValueError('Require |stop|<1')
    steps=targets(cfg.a,stop,cfg.step)
    if seed is None:
        from itertools import chain
        steps=chain((cfg.a,),steps)
    for i,a in enumerate(steps):
        name=directory/f'step_{i:04d}.npz'
        if name.exists():
            raise FileExistsError(name)
        w=cfg.guess if prev is None else complex(prev['w'])
        if a0 is not None:
            old=float(prev['a'])
            w+=(a-old)*(w-w0)/(old-a0)
        here=replace(cfg,a=a,guess=w,initial=None)
        state=solve(here,prev,verbose)
        save(name,state)
        if not state['converged'] or (accept is not None and not accept(state,prev)):
            raise RuntimeError(f'Inspect stopped candidate at {name}')
        yield name,state
        if prev is not None:
            a0,w0=float(prev['a']),complex(prev['w'])
        prev=state
