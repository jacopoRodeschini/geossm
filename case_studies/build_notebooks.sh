#!/usr/bin/env bash
# Regenerate the executed case-study notebooks rendered in the documentation.
#
# The scripts in case_studies/ are the source of truth: their `# %%` code
# cells and `# %% [markdown]` text cells are converted to notebooks with
# jupytext, executed in place (outputs are stored in the .ipynb), and
# written to docs/source/case_studies/. The docs build never executes them
# (`nb_execution_mode = "off"` in docs/source/conf.py), because they need a
# GPU, external data and long model fits.
#
# Requirements: an environment with geossm, a GPU-enabled JAX, and the
# docs extras (`pip install -e ".[docs]"`, which provides jupytext and
# myst-nb) plus `ipykernel`.
#
# Usage (from anywhere in the repository):
#   case_studies/build_notebooks.sh                       # all documented case studies
#   case_studies/build_notebooks.sh LRSSM_agri_PM10_PM25  # just one
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/docs/source/case_studies"
mkdir -p "$OUT"

if [ "$#" -eq 0 ]; then
    set -- LRSSM_agri_PM10_PM25 LRSSM_grins_PM10_benchmark
fi

for name in "$@"; do
    name="$(basename "$name" .py)"
    nb="$OUT/$name.ipynb"
    echo ">>> $name"
    jupytext --to ipynb --set-kernel python3 --output "$nb" "$ROOT/case_studies/$name.py"
    jupyter execute --inplace --timeout=-1 "$nb"
done
