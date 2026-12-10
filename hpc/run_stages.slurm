#!/bin/bash
#SBATCH --job-name=grnforge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32                # stage 3 trains one model per core (process pool); stages 2 and 4 use few
#SBATCH --mem=80G                         # set per dataset at submission, from the probe's measured peak + 10-20 %
#SBATCH --time=01:00:00                   # set per dataset at submission; stage 3 resumes, so a timeout loses little
#SBATCH --mail-type=FAIL,TIME_LIMIT
#
# Runs GRNforge stages 2-4 (or a subset) for one dataset on the UGent VSC, from this clone of the repository.
# The dataset's paths come from a JSON config (see scripts/GRNforge/grn_prediction/run_config.py), kept in the
# run folder next to the outputs. Stage 1 is not run here: its outputs are inputs of the config.
#
#   sbatch -M <cluster> --cpus-per-task=N --mem=XG --time=HH:MM:SS --output=<run folder>/logs/%x_%j.out \
#          --export=ALL,GRNFORGE_CONFIG=<run folder>/config.json,STAGES="2 3 4" hpc/run_stages.slurm
#
# Resumable: with "resume": true in the config, stage 3 skips chunks whose output is complete, so the same line
# continues a run that hit its walltime (run it with STAGES="3 4" to skip stage 2).
# STAGES may also hold "check": print the shape and value range of the config's input matrices (takes seconds).
set -euo pipefail
: "${GRNFORGE_CONFIG:?set GRNFORGE_CONFIG (--export=ALL,GRNFORGE_CONFIG=...)}"
STAGES=${STAGES:-"2 3 4"}

# Software from the module tree of the cluster the job runs on; one toolchain generation (2023a).
source /usr/share/lmod/lmod/init/bash
module --force swap "cluster/${SLURM_CLUSTER_NAME:?not in a Slurm job}"
module --nx load Single-cell-python-bundle/2024.02-foss-2023a XGBoost/2.1.3-gfbf-2023a pySCENIC/0.12.1-20240311-foss-2023a
# GimmeMotifs is only needed to unpickle a motif mapping that holds gimmemotifs objects (stage 1's output). A mapping
# with plain string keys works without it. Not every cluster has the module (donphan has not).
if module is-avail GimmeMotifs/0.17.2-foss-2023a 2>/dev/null; then module --nx load GimmeMotifs/0.17.2-foss-2023a; fi

# The pipeline parallelises with worker processes (stage 3: one single-threaded XGBoost model per worker; stage 4:
# AUCell and binarisation pools). BLAS/OpenMP threads stay at 1: threads in a parent that later forks can deadlock
# the workers, and threaded workers would oversubscribe the cores.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# The VSC sets OMP_PROC_BIND=TRUE: once libgomp loads it pins the process, and every forked worker, to one CPU.
unset OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY
export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
# numba's on-disk cache (binarisation kernels) goes to node-local disk, not into the repository
export NUMBA_CACHE_DIR=${VSC_SCRATCH_NODE:-/tmp}/numba_cache_${SLURM_JOB_ID}

# sbatch runs a copy of this script, so it cannot locate the clone itself: submit from the clone's root.
cd "${SLURM_SUBMIT_DIR:?}"
[ -f scripts/GRNforge/grn_prediction/baseGRN.py ] || { echo "submit from the repository root"; exit 1; }

echo "job=${SLURM_JOB_ID} cluster=${SLURM_CLUSTER_NAME} host=$(hostname) cpus=${SLURM_CPUS_PER_TASK} \
mem=${SLURM_MEM_PER_NODE:-?}M git=$(git rev-parse --short HEAD 2>/dev/null || echo none)$(git diff --quiet 2>/dev/null || echo '+dirty') \
stages='${STAGES}' config=${GRNFORGE_CONFIG} start=$(date -Is)"
echo "cores usable by this process: $(python -c 'import os; print(len(os.sched_getaffinity(0)))')"
module list 2>&1 | tail -n +2
python -c "import numpy, pandas, anndata, scipy, sklearn, xgboost, numba, pyscenic, ctxcore; \
print('numpy', numpy.__version__, 'pandas', pandas.__version__, 'anndata', anndata.__version__, 'xgboost', xgboost.__version__, \
'numba', numba.__version__, 'pyscenic', pyscenic.__version__)"

for stage in $STAGES; do
  if [ "$stage" = check ]; then
    python - <<'PY'
import json, os, numpy as np, anndata as ad, scipy.sparse as sp
cfg = json.load(open(os.environ['GRNFORGE_CONFIG']))
m = {}
for key in ('expression_h5ad', 'geneactivity_h5ad', 'annotation_h5ad'):
    if key not in cfg: continue
    a = ad.read_h5ad(cfg[key], backed='r'); m[key] = a
    if 'X' not in a.file: print(f'{key}: {a.shape}, no X'); continue
    X = a.X[:min(500, a.n_obs)]
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    print(f'{key}: {a.shape}, X {X.dtype}, first {len(X)} cells: max {X.max():.4g}, '
          f'integer-valued {bool(np.all(X == np.round(X)))}, var has pct_dropout_by_counts: {"pct_dropout_by_counts" in a.var}')
e, g = m.get('expression_h5ad'), m.get('geneactivity_h5ad')
if e is not None and g is not None:
    print(f'genes in both: {len(set(e.var_names) & set(g.var_names))}; cells in both: {len(set(e.obs_names) & set(g.obs_names))}')
PY
    continue
  fi
  case $stage in
    2) script=scripts/GRNforge/grn_prediction/baseGRN.py ;;
    3) script=scripts/GRNforge/grn_prediction/modelling_v5.py ;;
    4) script=scripts/GRNforge/grn_postprocessing/grn_postprocessing.py ;;
    *) echo "unknown stage $stage"; exit 1 ;;
  esac
  t0=$(date +%s)
  echo "=== stage $stage start $(date -Is)"
  timefile=$(mktemp)
  /usr/bin/time -v -o "$timefile" python "$script"
  echo "=== stage $stage done in $(( $(date +%s) - t0 )) s; $(grep -E 'Maximum resident' "$timefile" | sed 's/^[[:space:]]*//')"
  rm -f "$timefile"
done
