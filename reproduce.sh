#!/bin/sh
# Explicit replication of the two new solves and the independent reference only.
set -eu
cd "$(dirname "$0")"
out=${1:-replica}
mkdir "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m metrics solve examples/rw_polar.json "$out/rw0.npz" > "$out/rw0.log" 2>&1
python -m metrics solve examples/rw_axial.json "$out/rw1.npz" > "$out/rw1.log" 2>&1
python -m metrics solve examples/reference.json "$out/reference.npz" > "$out/reference.log" 2>&1
python audit.py --run "$out" --output "$out/audit" > "$out/audit.log"
cat "$out/audit.log"
