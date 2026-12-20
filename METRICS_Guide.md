# METRICS experiment guide

This guide uses the files in `METRICS_Unified.zip`. The controlled result is (n, ell, m) = (0, 2, 2) at a/M = 0.95, with maximum Chebyshev degree 32 and angular offset 15. The other examples below describe future user-directed calculations. They were not used to generate new spectra in this phase.

## 1. Start from an existing state

From the extracted root, use Python 3.12 and a fresh environment. Use the source in place or install the pure Python wheel included under `wheel/`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python -m metrics check validation/rw0.npz
python -m metrics point validation/rw1.npz --r 4 --x 0.25
```

The two RW states are `rw0.npz` (polar-led) and `rw1.npz` (axial-led). The matched harmonic states are `m2p0_a950_N32K8.npz` and `m2p1_a950_N32K8.npz`. All are under `validation/`. The final zero or one after p denotes reflection. The reference is `validation/reference.npz`.

For a new calculation, edit a copy of a JSON input in `examples/` or construct a Python configuration. Use new output paths.

```sh
python -m metrics solve examples/rw_polar.json work/p.npz --blocks work/blocks.npz
python -m metrics check work/p.npz --fields work/offgrid.npz
```

The first command starts from a rounded frequency. The blocks are optional. Use `assemble` in place of `solve` with just a configuration and output name to get the blocks alone. The defaults, file schemas and replication commands are in `README.md`.

## 2. Change resolution or spin

```python
from dataclasses import replace
import metrics as mt
from metrics.diagnostics import residuals

s = mt.load("validation/rw0.npz")
cfg = mt.Config(gauge="rw", a=float(s["a"]), n=0, ell=2, m=2,
                parity="polar", Ny=32, Nchi=15, guess=complex(s["w"]),
                tol=2e-12, maxit=12, step=0.01)
fine = replace(cfg, Ny=36)
candidate = mt.solve(fine, initial=s)
mt.save("work/radial.npz", candidate)
print(candidate["converged"], candidate["w"], residuals(candidate)[0])
```

Use `gauge="harmonic"` with a harmonic seed. The two solvers never convert one another's state. The interpolation holds y = r+/r fixed and copies common angular labels. A lower radial resolution samples the old function at the new nodes and can alias unresolved content. Inspect coefficient tails when reducing resolution.

Vary Ny alone, then Nchi alone in increments of two, and then quadrature Q if aliasing is a concern. Use the same physical cutoffs and off-grid domain for each gauge. The default Q changes with Nchi. Set Q explicitly above the largest ell_max when isolating angular truncation from quadrature. For each candidate store both parts of omega, step history, all ten off-grid Einstein residuals, harmonic constraints when applicable and a normalized field comparison. The last Newton step is not a truncation-error estimator.

For continuation in either direction, set `step` positive. Start at the spin in the seed. The following function does nothing until called with a target and a branch check supplied by the researcher.

```python
def track(stop, folder, accept):
    for path, state in mt.follow(cfg, stop, folder, seed=s, accept=accept):
        print(path, state["a"], state["w"])
```

Each accepted state seeds the next. The first step reuses the frequency, and later ones use a secant prediction. The optional callback receives (state, previous). Return false to stop after saving the candidate. Without this callback the iterator checks only step convergence. A near-degeneracy can require smaller steps and more than one initial vector. To resume, load the last accepted checkpoint, replace cfg.a and cfg.guess with its values, and choose a new output directory. For the CLI set `initial` in the JSON and run `python -m metrics continue my_input.json work/steps --stop TARGET` with a numeric target.

## 3. Target an overtone

For 122 choose n = 1 and ell = m = 2. Use a frequency guess near the intended branch and ideally a checked first-overtone eigenfunction at a nearby spin. Here the caller supplies the complex guess. Both parities can be targeted independently.

```python
from metrics import teukolsky as cf

def overtone(a, guess, gauge, parity, seed=None):
    q = mt.Config(gauge=gauge, a=a, guess=guess, n=1, ell=2, m=2,
                  parity=parity, Ny=32, Nchi=15)
    return mt.solve(q, initial=seed)

def reference_122(a, guess):
    return cf.solve_cf(a, guess, n=1, ell=2, m=2, inversion=1,
                       count=18, N=400, tol=2e-13, residual_tol=1e-10)
```

The metric operator has no overtone selector. The n label records intent. The independent series uses inversion n by default. An inversion is not a branch certificate. Check the selected root with a nearby guess, a change of series truncation and continuity of the metric and radiation. Neither a 122 root nor a 122 ladder has been validated in this delivery. The current basis requires 2 <= m <= ell and |a| < 1.

## 4. Evaluate fields and compare curvature

```python
from metrics import fields
import numpy as np

r = np.array([4.0])
x = np.array([0.25])
h, dh, ddh = mt.jets(s, r, x, chart="bl", physical=True)
obs = mt.evaluate(s, r, x, chart="ingoing", physical=True)
print(obs["psi4"], obs["psi"], obs["E"])
ref = mt.load("validation/reference.npz")
z_metric = mt.normalized_psi(s, r, x)
z_series = cf.normalized_psi(ref, r, x)
print(z_metric, z_series)
```

Supply radii outside the outer horizon and x = cos(theta) strictly between -1 and 1. The functions return a tensor product grid. Use `fields.regular_amplitudes(s, y, x)` to evaluate the polynomial limits at y = 0 or 1. The unweighted RW tensor has genuine gauge poles. Derivatives are with respect to r and theta, not y and x. Even in another chart, t_bl and phi_bl specify the event in BL coordinates. The default factored jets include phase derivatives.

For a later Fig. 11 comparison of [arXiv 2312.08435](https://arxiv.org/abs/2312.08435), first obtain your own matched spin 0.9 states and reference. Set x = 0 and BL time and azimuth to zero. Use your desired radii from r+ + 0.01 to 20 or 200 in batches. Evaluate `normalized_psi` separately for each state. Compare the absolute values of the real and imaginary parts of the resulting complex psi. Each state uses its own complex value at (r,x) = (3,0). Check the anchor is safely nonzero for other modes. A different anchor can be passed as a pair.

For comparisons of regularized separated factors, use `fields.reduced_psi(s,r,x)` with `R,S = cf.profile(ref,r,x)` and `R[:,None]*S[None,:]`. Use the same grid, weights and one global complex scale. The utility `metrics.diagnostics.compare` returns the fitted multiplier, full relative least-squares discrepancy and two projected discrepancies. These differ from a normalized overlap mismatch. Never compare a peeled variable directly to the restored physical field.

## 5. Decide whether to keep a root

- Check convergence, rank and the final defect. Inspect pointwise as well as integrated residuals. Read the relative norm definitions on page 13 of the report.
- Check the four harmonic constraints in that gauge. A vanishing constraint alone does not exclude residual gauge solutions. Inspect nonzero radiative curvature and agreement of the identified branch.
- Investigate large changes with resolution, seed or step. Track the complex metric up to a single normalization within one gauge. Use curvature for cross-gauge comparisons.
- Keep equation version, input JSON, state, diagnostics and arithmetic environment together. A single matched frequency or test event cannot bound global eigenfunction error.
