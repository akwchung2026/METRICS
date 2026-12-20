# METRICS

**Metric pErTuRbations wIth speCtral methodS**

METRICS is a Python framework for computing black-hole quasinormal modes (QNMs) directly from the linearized field equations. This implementation computes gravitational quasinormal-mode frequencies and the associated metric perturbations of Kerr black holes in general relativity using hyperboloidal slicing, in both the **Regge–Wheeler** and **harmonic** gauges.

Rather than relying on the separability of the perturbation equations, METRICS expands the metric perturbations in a spectral basis and solves for the complex frequency and the spectral coefficients simultaneously. An independent Teukolsky continued-fraction solver is included for validation.

The package is intended as a research code base that can be adapted to other black-hole perturbation problems. The present implementation is restricted to linear vacuum gravitational perturbations of subextremal Kerr black holes (including Schwarzschild).

## Contents

- [Features](#features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Computing a quasinormal mode](#computing-a-quasinormal-mode)
- [Configuration](#configuration)
- [Python interface](#python-interface)
- [Numerical formulation](#numerical-formulation)
- [Validation and reproducibility](#validation-and-reproducibility)
- [Repository structure](#repository-structure)
- [Scope and limitations](#scope-and-limitations)
- [Citation](#citation)
- [Contributing](#contributing)
- [License](#license)

## Features

- **Direct metric perturbation solver:** computes both QNM frequencies and the corresponding metric eigenfunctions.
- **Two independent gauge formulations:** solves the ten linearized Einstein equations for six Regge–Wheeler-gauge potentials, or the ten reduced tensor wave equations for the harmonic-gauge metric components.
- **Hyperboloidal slicing:** incorporates ingoing-horizon and outgoing-infinity asymptotic behaviour in the perturbation ansatz and compactifies the radial domain.
- **Spectral discretization:** combines radial Chebyshev collocation with angular Galerkin projection in reflection-adapted bases.
- **Numerical operator assembly:** evaluates differential-operator coefficients from background geometry and basis functions without requiring a large symbolic derivation of every component of the perturbation equations.
- **Independent reference calculation:** solves the separated Teukolsky equation by a series and continued-fraction method.
- **Post-processing:** reconstructs metric components and derivatives, evaluates the linearized Einstein tensor and harmonic constraints, and computes the fourth Weyl scalar and Teukolsky variable.
- **Continuation and reproducibility:** supports checkpointing, resolution changes, spin continuation, inspection of operator blocks, and independent off-grid diagnostics.

The runtime requires Python and standard scientific Python packages; no Mathematica installation, external QNM-frequency database, or network service is needed for the calculations.

## Installation

### Requirements

The archived benchmark environment uses Python 3.12.16 and the following packages:

| Dependency | Tested version |
| --- | --- |
| NumPy | 2.3.5 |
| SciPy | 1.17.0 |
| SymPy | 1.14.0 |
| mpmath | 1.3.0 |

Use Python 3.12 for the pinned environment. The package metadata permits Python 3.10 or newer with compatible dependency versions, but those alternative environments have not all been validated.

Clone the repository or download and extract the source. Run the following commands **from the directory containing this README and `pyproject.toml`** (macOS/Linux):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

On systems where Python 3.12 is invoked as `python3`, use that executable instead after confirming its version. On Windows, activate the corresponding virtual environment using the shell-appropriate command.

A dedicated environment is recommended because the package imports as `metrics`, which may conflict with unrelated Python packages of the same name.

For reproducible runs, and to avoid excessive BLAS threading, start with:

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
```

Run the regression tests:

```bash
python -m unittest discover -s tests -v
```

The twelve tests exercise the geometry, spectral basis, operator assembly, coordinate transformations, Newton update, checkpoint transfer, and archived benchmark states. They do not perform new full QNM eigenvalue solves.

## Quick start

### Inspect an existing solution

The repository contains saved solutions for the fundamental gravitational mode $(n,\ell,m)=(0,2,2)$ of a Kerr black hole with dimensionless spin $a=0.95$. You can inspect the solutions without running a new eigensolve:

```bash
python -m metrics check validation/rw0.npz
python -m metrics check validation/m2p1_a950_N32K8.npz
```

The first command evaluates the Regge–Wheeler polar-led solution. The second checks the harmonic axial-led solution, including its harmonic constraints.

Evaluate the complex Teukolsky variable at $r/M=4$ and $\cos\theta=0.25$:

```bash
python -m metrics point validation/rw1.npz --r 4 --x 0.25
python -m metrics point validation/reference.npz --r 4 --x 0.25
```

The point diagnostic normalizes each solution separately at $r/M=3$, $\theta=\pi/2$, and evaluates both solutions at the same Boyer–Lindquist event.

### Run the independent Teukolsky reference

```bash
python -m metrics solve examples/reference.json work/reference.npz
```

The reference configuration targets the 022 mode at $a=0.95$. The archived result is

```text
M omega = 0.7463199987169309 - 0.0531490080459825 i
```

This is an independent reference, not a frequency imposed on METRICS.

## Computing a quasinormal mode

METRICS provides a command-line interface driven by JSON configuration files. The examples in [`examples/`](examples/) target the same 022 mode in both reflection sectors.

### Regge–Wheeler gauge

```bash
python -m metrics solve examples/rw_polar.json work/rw_polar.npz
python -m metrics solve examples/rw_axial.json work/rw_axial.npz
```

### Harmonic gauge

```bash
python -m metrics solve examples/harmonic_polar.json work/harmonic_polar.npz
python -m metrics solve examples/harmonic_axial.json work/harmonic_axial.npz
```

Each command performs a separate nonlinear eigenvalue calculation. The output checkpoint contains the frequency, spectral coefficients, mode labels, numerical settings and Newton iteration history. The metric solvers do not use the Teukolsky reference eigenfunction.

The two gauges use different algebraic solvers: a weighted, rank-revealing least-squares solve in the Regge–Wheeler gauge and pivoted LU factorization in the harmonic gauge.

### Check the solution and export numerical fields

```bash
python -m metrics check work/harmonic_polar.npz --fields work/harmonic_diagnostics.npz
python -m metrics point work/rw_polar.npz --r 4 --x 0.25 --jets work/rw_jets.npz
```

Use a new `.npz` filename for every CLI output. The CLI creates parent directories as required and rejects existing output paths. A failed Newton termination test returns a nonzero status after saving the last candidate where possible; a failure during assembly or factorization may prevent a checkpoint from being written.

### Export the operator without solving

```bash
python -m metrics assemble examples/harmonic_polar.json work/harmonic_blocks.npz
```

Alternatively, pass `--blocks work/blocks.npz` to a metric `solve` command to save the local operator blocks during a solve. The exported arrays include `A0`, `A1`, `A2`, `B0`, `B1`, `C`, the radial differentiation matrices, collocation nodes, angular labels, and the configuration.

For all CLI options, run:

```bash
python -m metrics --help
python -m metrics solve --help
python -m metrics check --help
```

## Configuration

For example, a harmonic-gauge calculation of the polar-led 022 mode can be specified by the following JSON file:

```json
{
  "gauge": "harmonic",
  "a": 0.95,
  "n": 0,
  "ell": 2,
  "m": 2,
  "parity": "polar",
  "Ny": 32,
  "Nchi": 15,
  "Q": 32,
  "guess": [0.746, -0.053],
  "precision": "double",
  "tol": 2e-12,
  "maxit": 12
}
```

Save this as, for example, `harmonic_022.json`, then run:

```bash
python -m metrics solve harmonic_022.json work/harmonic_022.npz
```

The explicit quadrature order in this illustrative configuration differs from the automatically selected order in the archived examples. It is not the configuration used to generate the benchmark table below.

| Parameter | Description |
| --- | --- |
| `gauge` | `"rw"` (Regge–Wheeler) or `"harmonic"`. |
| `a` | Dimensionless Kerr spin; the current solver requires $\lvert a\rvert<1$. |
| `n` | Overtone label. The metric operator itself does not select a root using this label. |
| `ell`, `m` | Target angular labels; the current interface requires $2\le m\le\ell\le m+N_\chi$. |
| `parity` | `"polar"` or `"axial"` (Schwarzschild-led sector), or `"even"` or `"odd"` (literal equatorial reflection). |
| `Ny` | Maximum radial Chebyshev degree $N_y\ge2$. There are $N_y+1$ radial nodes. |
| `Nchi` | Maximum angular offset $N_\chi$. The public configuration interface currently requires a positive odd integer. The maximum basis multipole is $\ell_{\max}=m+N_\chi$. |
| `Q` | Number of Gauss–Legendre angular quadrature nodes, independent of truncation. If specified, it must exceed $\ell_{\max}$. The default (`null`) selects it automatically. |
| `guess` | Initial complex frequency as `[real, imaginary]`; values are in units of $M^{-1}$ with $M=1$. |
| `precision` | `"double"` in either gauge; `"mixed"` is also available for the harmonic solver. |
| `tol`, `maxit` | Newton step tolerance and maximum number of iterations. |
| `initial` | Path to an optional compatible metric checkpoint. Relative paths are interpreted from the current working directory. |
| `step` | Positive spin increment for continuation. |
| `kind` | Radial collocation rule: `"gauss"` or `"second"`; harmonic additionally supports `"horizon"`. |
| `rcond`, `svd` | Regge–Wheeler relative numerical rank tolerance and optional final singular-value diagnostic. |

Mixed precision uses platform-dependent extended-precision harmonic local assembly and residual evaluation, but the LU factorization and stored spectral coefficients use complex double precision. This is not a full arbitrary-precision solver.

The independent Teukolsky configuration uses `N` for the highest radial series index, `count` for the angular basis size, `inversion` for the continued-fraction inversion, and `residual_tol` and `maxeval` for reference root controls. See [`examples/reference.json`](examples/reference.json).

Changing only the overtone label does not guarantee convergence to an overtone. Supply an appropriate complex initial guess and, preferably, a validated eigenfunction from a nearby parameter point. Always verify the resulting branch.

## Python interface

### Solve and validate a mode

The Python API provides direct access to the same solvers as the CLI:

```python
import metrics as mt
from metrics.diagnostics import residuals

cfg = mt.Config(
    gauge="harmonic",
    a=0.95,
    n=0,
    ell=2,
    m=2,
    parity="polar",
    Ny=32,
    Nchi=15,
    guess=0.746 - 0.053j,
    precision="double",
)

state = mt.solve(cfg, verbose=True)

print("M omega =", complex(state["w"]))
print("Newton converged:", bool(state["converged"]))

summary, grid = residuals(state)
print("Einstein defect:", summary["E_rel"])
print("Harmonic defect:", summary["C_rel"])

mt.save("work/harmonic_022_api.npz", state)
```

For the Regge–Wheeler gauge, use `gauge="rw"`. The `C_rel` harmonic diagnostic is reported only for harmonic configurations. The lower-level Python `save` function overwrites an existing filename, so take care to use distinct paths.

### Increase spectral resolution

A saved eigenfunction can seed a new calculation at another resolution. For example, the following increases the radial truncation while keeping the angular truncation fixed:

```python
from dataclasses import replace
import metrics as mt

seed = mt.load("validation/rw0.npz")

cfg = mt.Config(
    gauge="rw",
    a=float(seed["a"]),
    n=0,
    ell=2,
    m=2,
    parity="polar",
    Ny=32,
    Nchi=15,
    guess=complex(seed["w"]),
    Q=32,
)

fine = mt.solve(replace(cfg, Ny=36), initial=seed)
print(complex(fine["w"]), bool(fine["converged"]))
mt.save("work/rw_refined.npz", fine)
```

The transfer interpolates the regularized radial functions at fixed compact coordinate and copies common angular labels. The gauge, azimuthal number and reflection sector must be compatible. Transfer between gauges is not implemented.

For meaningful convergence studies, vary radial and angular resolution separately, and control quadrature order independently. The change in frequency between successive spectral orders and the independent reference error are useful complementary diagnostics.

### Continue in spin

Given a compatible checkpoint, `mt.follow` uses the preceding solution as an initial guess and makes a secant frequency prediction after sufficient accepted steps:

```python
from dataclasses import replace
import metrics as mt

seed = mt.load("validation/rw0.npz")

cfg = mt.Config(
    gauge="rw",
    a=float(seed["a"]),
    n=0,
    ell=2,
    m=2,
    parity="polar",
    Ny=32,
    Nchi=15,
    guess=complex(seed["w"]),
    step=0.01,
)

for path, candidate in mt.follow(cfg, stop=0.93, directory="work/spin_scan", seed=seed):
    print(path, float(candidate["a"]), complex(candidate["w"]))
```

Choose a new output directory or unused checkpoint filenames. By default, continuation accepts candidates satisfying the Newton termination test; it does not automatically establish physical mode identity. To add branch checks, supply an `accept(candidate, previous)` callback.

See [the experiment guide](METRICS_Guide.md) for additional continuation and overtone examples.

### Reconstruct the metric and compare the curvature

```python
import numpy as np
import metrics as mt
from metrics import teukolsky as cf

state = mt.load("validation/m2p1_a950_N32K8.npz")
reference = mt.load("validation/reference.npz")

r = np.linspace(3.0, 20.0, 20)
chi = np.array([0.0])  # equatorial plane

# Physical covariant components and their first and second derivatives
h, dh, ddh = mt.jets(state, r, chi, chart="bl", physical=True)

# Curvature, trace, gauge constraint and full linearized Einstein tensor
fields = mt.evaluate(state, r, chi, chart="ingoing", physical=True)
psi4 = fields["psi4"]

# Independently normalized complex Teukolsky variables
psi_metric = mt.normalized_psi(state, r, chi)
psi_cf = cf.normalized_psi(reference, r, chi)

relative_error = np.abs(psi_metric - psi_cf) / np.abs(psi_cf)
print(relative_error[:, 0])
```

Here the Teukolsky variable is $\psi=(r-ia\cos\theta)^4\psi_4$ in units $M=1$, where $\psi_4$ denotes the linearized fourth Weyl scalar in the background Kinnersley tetrad. The background value of $\psi_4$ vanishes.

The physical fields use the Boyer–Lindquist event $t=\phi=0$ by default. The radial and angular inputs form a tensor-product grid, and metric derivatives are ordered with respect to the coordinates of the requested chart. Use exterior radii and $-1<\chi<1$. The physical coordinate components may exhibit coordinate or gauge singularities, so do not evaluate them directly at the endpoints. In particular, the Regge–Wheeler representative retains horizon poles even after transformation to hyperboloidal coordinates.

For endpoint limits of the regularized spectral amplitudes, use `metrics.fields.regular_amplitudes`. Process large field grids in batches to reduce temporary memory usage. The default `normalized_psi` anchor is $(r,\chi)=(3,0)$, and the anchor must be finite and nonzero for each solution. Relative errors at that point are fixed by normalization, not an independent accuracy test.

## Numerical formulation

METRICS uses geometrized units $G=c=M=1$, the metric signature $(-,+,+,+)$, and the Fourier convention

$$
h_{\mu\nu}\propto e^{-i\omega\tau+im\varphi}.
$$

The radial coordinate is compactified as $y=r_+/r$, where $r_+$ is the outer Kerr horizon. The computational domain extends from future null infinity ($y=0$) to the future event horizon ($y=1$). With $\chi=\cos\theta$, the regularized metric amplitudes are expanded in Chebyshev polynomials of $2y-1$ and reflection-adapted angular basis functions.

In the Regge–Wheeler gauge, the six regularized metric potentials are determined by retaining all ten components of $\delta G_{\mu\nu}=0$.

In the harmonic gauge, the ten metric perturbation components obey the reduced wave equations

$$
\bar\Box h_{\mu\nu}+2\bar R_{\mu\alpha\nu\beta}h^{\alpha\beta}=0.
$$

The harmonic condition is not imposed as four additional algebraic equations in the eigensolve. Instead, its violation,

$$
C_\mu=\bar\nabla^\nu h_{\mu\nu}-\frac12\bar\nabla_\mu h,
$$

is evaluated independently on the reconstructed solution. Satisfaction of the reduced equations alone is not a proof that the gauge constraint vanishes.

After discretization, each formulation yields a quadratic matrix pencil,

$$
\mathsf M(\omega)\mathbf x
=(\mathsf M_0+\omega\mathsf M_1+\omega^2\mathsf M_2)\mathbf x=0.
$$

A nonzero component of the spectral eigenvector is fixed to remove its arbitrary overall complex normalization. Newton–Raphson iteration updates both the frequency and the remaining amplitudes. A frequency guess and an independent cold-start vector or a transferred checkpoint initialize the iteration.

For odd $N_\chi=2K-1$, there are $10K(N_y+1)$ equations in either formulation. The harmonic pencil has $10K(N_y+1)$ unknowns, whereas the Regge–Wheeler pencil has $6K(N_y+1)$ unknowns. Matching spectral cutoffs therefore does not imply equal matrix dimensions or identical trial spaces.

For implementation details, see [the technical report](report/METRICS_Unified.pdf) and [the experiment guide](METRICS_Guide.md).

## Validation and reproducibility

### Archived Kerr benchmark

The following values are taken from the **included checkpoint audit** at $a=0.95$, $(n,\ell,m)=(0,2,2)$, $(N_y,N_\chi)=(32,15)$, and $Q=26$. Both gauges in this particular benchmark use double precision.

The independent Teukolsky reference is $M\omega_{\rm CF}=0.7463199987169309-0.0531490080459825i$.

| Gauge | Sector | Relative error in $\Re\omega$ | Relative error in $\Im\omega$ | Relative Einstein defect | Relative harmonic defect |
| --- | --- | ---: | ---: | ---: | ---: |
| Regge–Wheeler | Axial-led | $3.39\times10^{-9}$ | $7.18\times10^{-8}$ | $8.86\times10^{-6}$ | — |
| Regge–Wheeler | Polar-led | $5.21\times10^{-9}$ | $1.77\times10^{-7}$ | $4.74\times10^{-6}$ | — |
| Harmonic | Axial-led | $1.90\times10^{-10}$ | $1.16\times10^{-9}$ | $2.46\times10^{-6}$ | $6.14\times10^{-8}$ |
| Harmonic | Polar-led | $1.14\times10^{-9}$ | $5.24\times10^{-8}$ | $1.87\times10^{-6}$ | $5.73\times10^{-8}$ |

The relative frequency errors are componentwise absolute differences divided by the absolute reference component. The independent Einstein and harmonic defects are obtained on an off-grid $38\times31$ Gauss–Legendre grid over $0.01\le y\le0.99$, using scaled ingoing components and a compact-coordinate norm divided by the corresponding metric norm. These are diagnostic norms, not invariant spacetime norms or uniform error bounds over the entire exterior.

Complete data are in [`audit/benchmark.csv`](audit/benchmark.csv). The normalized curvature at a separate test event is recorded in [`audit/smoke.csv`](audit/smoke.csv); its relative complex difference from the reference ranges from approximately $2.8\times10^{-10}$ to $1.8\times10^{-7}$ across the four archived states. These numbers describe the included tests and should not be interpreted as accuracy guarantees at arbitrary spin, mode, or resolution.

### Reproduce the archive diagnostics

```bash
python audit.py --output work/audit
```

This recomputes the independent field diagnostics and curvature comparison from the supplied checkpoints, without solving for new eigenpairs.

To repeat the archived Regge–Wheeler solves and the independent Teukolsky reference, then compare them with the two stored harmonic solutions:

```bash
sh reproduce.sh replica
```

Use a fresh output directory. The two harmonic solutions are read from the archive by this script; to compute new harmonic solutions, invoke the harmonic example configurations separately. Floating-point reductions, numerical ranks, and last digits of results may vary with the BLAS/LAPACK implementation and arithmetic environment.

For a new numerical result, check all of the following:

1. Newton termination and the numerical residual of the pencil.
2. Relative full Einstein-equation residuals on an independent grid.
3. Harmonic constraints, where applicable.
4. Convergence under changes in radial and angular truncation and quadrature.
5. Physical mode identification using the complex frequency, nonzero radiative curvature, and continuity of the eigenfunction.

A small Newton update, a small matrix residual, or agreement at one curvature-normalization point is not sufficient by itself to establish a physically accurate eigenmode.

## Repository structure

```text
METRICS/
├── metrics/
│   ├── __main__.py       # Command-line interface
│   ├── kerr.py           # Kerr background geometry and angular utilities
│   ├── coordinates.py    # Coordinate transformations and compactification
│   ├── asymptotics.py    # Asymptotic factors and component weights
│   ├── harmonic.py      # Harmonic-gauge operator and tensor basis
│   ├── rw.py            # Regge–Wheeler-gauge operator and reconstruction
│   ├── einstein.py      # Linearized Einstein operator
│   ├── variation.py     # Curvature variation and metric derivatives
│   ├── pencil.py        # Local blocks and frequency-dependent factors
│   ├── newton.py        # Rectangular Newton linear-system routines
│   ├── solver.py        # Configuration, assembly, solves and checkpoint IO
│   ├── continuation.py  # Spin and eigenfunction continuation
│   ├── fields.py        # Metric and curvature evaluation
│   ├── diagnostics.py   # Off-grid residuals and field comparisons
│   └── teukolsky.py      # Independent separated reference solver
├── examples/            # JSON inputs for both gauges and the reference
├── validation/          # Archived checkpoints and validation logs
├── audit/               # Benchmark tables and numerical test events
├── tests/               # Regression tests
├── report/              # Technical report and its LaTeX source
├── audit.py             # Recompute archived diagnostics
├── reproduce.sh         # Reproduce the archived comparison
├── METRICS_Guide.md     # Detailed numerical experiment guide
├── requirements.txt     # Pinned runtime dependencies
├── pyproject.toml       # Python package metadata
└── README.md
```

The original distribution also includes a prebuilt Python wheel and an SHA-256 file manifest. Source installation is recommended for researchers who intend to modify the implementation. If a manifest is retained in a new release, regenerate it to match that release's files.

## Scope and limitations

- The current public configuration interface supports subextremal Kerr, $m\ge2$, $\ell\ge m$, and odd positive angular truncation $N_\chi$. The special low multipoles, extremal limit and even angular cutoffs are not supported by this interface.
- The solver targets an eigenpair near an initial guess; it is not a global eigenspectrum enumeration algorithm. The overtone label records the intended mode, and root identification requires independent checks.
- Hyperboloidal slicing facilitates boundary treatment but does not make every tensor representative regular or guarantee that truncation errors vanish. Reconstruction close to the horizon, the axes, or far into the asymptotic region can be sensitive to cancellation and overflow.
- The dense numerical linear algebra can require substantial memory at high resolution. At $(32,15)$, a single complex-double matrix occupies approximately 64 MiB in the Regge–Wheeler gauge and 106 MiB in the harmonic gauge. Factorization, copies and temporary arrays require additional storage. Several GiB of free RAM are recommended for the example calculations.
- The packaged validation cases establish performance for the included settings. A new spin, overtone, precision or resolution should be validated independently.
- This release solves the linear vacuum Einstein equations. Extensions to other physical scenarios require the appropriate background geometry, field equations, asymptotic conditions, numerical representation and independent validation.

## Citation

If you use METRICS in research, please cite the original work on gravitational perturbations of Kerr black holes:

- A. K.-W. Chung, P. Wagle and N. Yunes, [arXiv:2312.08435](https://arxiv.org/abs/2312.08435).

For the broader development of the METRICS asymptotic formulation, see:

- A. K.-W. Chung and N. Yunes, [arXiv:2406.11986](https://arxiv.org/abs/2406.11986).

For the continued-fraction method used in the independent reference calculation, see:

- E. W. Leaver, *An analytic representation for the quasi-normal modes of Kerr black holes*, Proc. R. Soc. Lond. A **402**, 285 (1985), [doi:10.1098/rspa.1985.0119](https://doi.org/10.1098/rspa.1985.0119).

The citation for the extended Regge–Wheeler and harmonic-gauge implementation will be added when the accompanying manuscript is publicly available.

Please also record the repository release or commit used in any published calculation, together with the gauge, mode labels, spectral cutoffs, quadrature order and precision.

## Contributing

Bug reports and suggestions are welcome. To report a numerical issue, please include:

- The relevant version or Git commit.
- The complete input configuration and initial guess or checkpoint.
- Python and dependency versions, operating system, and precision settings.
- The numerical output, convergence history, and independent residual diagnostics.
- A minimal reproducible example, where possible.

When changing numerical operators or conventions, retain the existing regression checks and add independent tests appropriate to the change.

## License

The terms governing use, modification and redistribution of the software are specified by the repository's `LICENSE` file. A citation is not a substitute for compliance with those terms.
