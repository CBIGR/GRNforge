#!/usr/bin/env bash
#
# run_pipeline_overnight.sh — unattended end-to-end run of the GRNforge pipeline
# against the bundled chr4-only PBMC10k test dataset.
#
# Usage (from the repository root):
#
#   ./run_pipeline_overnight.sh                      # full run: env + data + stages 1-4
#   nohup ./run_pipeline_overnight.sh &> /dev/null & # detached, survives logout
#
#   ./run_pipeline_overnight.sh --skip-env           # reuse the existing conda env
#   ./run_pipeline_overnight.sh --from 3             # start at stage 3
#   ./run_pipeline_overnight.sh --only 4             # run stage 4 alone
#   ./run_pipeline_overnight.sh --fresh              # ignore previous completion markers
#   ./run_pipeline_overnight.sh --preflight          # checks only, run nothing
#   ./run_pipeline_overnight.sh --max-cores 4        # pin every stage (via taskset) to N CPUs
#
# Completed steps leave a marker in logs/<run>/.state, so re-invoking after a failure
# resumes rather than redoing hours of work. --fresh clears them.
#
# Each step writes its own log under logs/<timestamp>/. Steps do NOT abort the run on
# failure: a later stage that depends on a failed one is skipped, but everything
# independent still gets attempted, so one overnight run surfaces as many problems as
# possible instead of dying at the first one.
#
# Known issues in the pipeline itself are catalogued in debugging.md. This script works
# around the environment-level ones (B1, B2, B8) and pins PYTHONHASHSEED to blunt the
# reproducibility problem (A5); the correctness bugs themselves are fixed in the scripts.

set -o pipefail

# ----------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------

ENV_NAME="${GRNFORGE_ENV:-grnforge_env}"
PYTHON_VERSION="3.11"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${REPO_ROOT}/logs/${RUN_ID}"
STATE_DIR="${REPO_ROOT}/logs/.state"

GENCODE_URL="https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_38/gencode.v38.annotation.gff3.gz"
GENCODE_GZ="${REPO_ROOT}/data/universal_files/gencode.v38.annotation.gff3.gz"
GENCODE_GFF="${REPO_ROOT}/data/universal_files/gencode.v38.annotation.gff3"

S1="scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py"
S2="scripts/GRNforge/grn_prediction/baseGRN.py"
S3="scripts/GRNforge/grn_prediction/modelling_v5.py"
S4="scripts/GRNforge/grn_postprocessing/grn_postprocessing.py"

DO_ENV=1
FROM_STAGE=1
TO_STAGE=4
FRESH=0
PREFLIGHT_ONLY=0
MAX_CORES=""

# ----------------------------------------------------------------------------------
# Argument parsing
# ----------------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-env)   DO_ENV=0; shift ;;
        --fresh)      FRESH=1; shift ;;
        --preflight)  PREFLIGHT_ONLY=1; shift ;;
        --from)       FROM_STAGE="$2"; shift 2 ;;
        --to)         TO_STAGE="$2"; shift 2 ;;
        --only)       FROM_STAGE="$2"; TO_STAGE="$2"; DO_ENV=0; shift 2 ;;
        --env)        ENV_NAME="$2"; shift 2 ;;
        --max-cores)  MAX_CORES="$2"; shift 2 ;;
        -h|--help)    sed -n '2,30p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *)            echo "unknown option: $1 (try --help)" >&2; exit 2 ;;
    esac
done

mkdir -p "${LOG_DIR}" "${STATE_DIR}"
[[ "${FRESH}" -eq 1 ]] && rm -f "${STATE_DIR}"/*.done

MAIN_LOG="${LOG_DIR}/00_run.log"

# ----------------------------------------------------------------------------------
# Logging helpers
# ----------------------------------------------------------------------------------

log()  { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "${MAIN_LOG}"; }
warn() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] WARN  $*" | tee -a "${MAIN_LOG}" >&2; }
fail() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] ERROR $*" | tee -a "${MAIN_LOG}" >&2; }

rule() { log "------------------------------------------------------------------"; }

secs_to_hms() {
    local t=$1
    printf '%02dh%02dm%02ds' $((t/3600)) $(((t%3600)/60)) $((t%60))
}

declare -a STEP_NAMES=()
declare -a STEP_STATUS=()
declare -a STEP_TIME=()

record() { STEP_NAMES+=("$1"); STEP_STATUS+=("$2"); STEP_TIME+=("$3"); }

# ----------------------------------------------------------------------------------
# Runtime environment
# ----------------------------------------------------------------------------------

# Deterministic set/dict iteration. See debugging.md A5 — without this, gene ordering
# (and therefore chunk membership and XGBoost feature-column order) changes per run.
export PYTHONHASHSEED=0

# Keep BLAS single-threaded. XGBoost already uses nthread=-1, and stage 4 forks a
# multiprocessing.Pool for the dip test — an inherited BLAS thread pool is the classic
# way that fork() deadlocks. See debugging.md section C.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Unbuffered, so a tailed log actually moves while a stage is running.
export PYTHONUNBUFFERED=1

cd "${REPO_ROOT}" || { echo "cannot cd to ${REPO_ROOT}" >&2; exit 1; }

# pip/conda stage downloads and package builds in TMPDIR, which defaults to /tmp.
# On this host /tmp is a separate, small root-filesystem mount that fills up long
# before the repo's own filesystem does (observed: "No space left on device" mid-
# download with /tmp at 96% full, while the repo's filesystem had 21G free). Point
# TMPDIR at something on the same filesystem as the repo instead.
export TMPDIR="${REPO_ROOT}/.tmp"
mkdir -p "${TMPDIR}"

# --max-cores: pin every stage (and everything it forks — xgboost's internal thread
# pool, the aucell/binarize multiprocessing.Pool workers in stage 4) to N CPUs via
# taskset. CPU affinity is inherited across fork(), so this is a single OS-level knob
# that caps all of them regardless of what each library thinks its thread count is —
# more reliable than chasing every library's own thread-count env var, especially
# since xgboost's "nthread": -1 in modelling_v5.py's params doesn't read OMP_NUM_THREADS.
CPU_PREFIX=()
if [[ -n "${MAX_CORES}" ]]; then
    if command -v taskset >/dev/null 2>&1; then
        CPU_PREFIX=(taskset -c "0-$((MAX_CORES - 1))")
    else
        echo "WARN: --max-cores ${MAX_CORES} requested but taskset is not available — running unrestricted" >&2
        MAX_CORES=""
    fi
fi

# ----------------------------------------------------------------------------------
# Conda
# ----------------------------------------------------------------------------------

activate_conda() {
    local candidates=()
    local conda_sh=""

    # Non-interactive subshells don't source ~/.bashrc, so `conda` as set up by
    # `conda init` (a shell function) is often not on PATH here even though it works
    # interactively. Find conda.sh directly instead of relying on the `conda` command.
    if [[ -n "${CONDA_EXE:-}" ]]; then
        candidates+=("$(dirname "$(dirname "${CONDA_EXE}")")/etc/profile.d/conda.sh")
    fi
    if command -v conda >/dev/null 2>&1; then
        local base
        base="$(conda info --base 2>/dev/null)" && candidates+=("${base}/etc/profile.d/conda.sh")
    fi
    candidates+=(
        "${HOME}/Software/miniconda3/etc/profile.d/conda.sh"
        "${HOME}/miniconda3/etc/profile.d/conda.sh"
        "${HOME}/anaconda3/etc/profile.d/conda.sh"
        "/opt/conda/etc/profile.d/conda.sh"
    )
    # Last resort: pull the path out of ~/.bashrc's own conda-init line.
    if [[ -f "${HOME}/.bashrc" ]]; then
        local from_bashrc
        from_bashrc="$(grep -oE '[^ ]*etc/profile\.d/conda\.sh' "${HOME}/.bashrc" | head -1)"
        [[ -n "${from_bashrc}" ]] && candidates+=("${from_bashrc}")
    fi

    for c in "${candidates[@]}"; do
        if [[ -f "${c}" ]]; then
            conda_sh="${c}"
            break
        fi
    done

    if [[ -z "${conda_sh}" ]]; then
        fail "conda not found — checked PATH, CONDA_EXE, common install dirs, and ~/.bashrc"
        return 1
    fi

    # shellcheck disable=SC1090
    source "${conda_sh}" || return 1
    log "conda: ${conda_sh}"
    return 0
}

build_env() {
    log "creating conda env '${ENV_NAME}' (python ${PYTHON_VERSION})"

    if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        log "env '${ENV_NAME}' already exists — removing it for a clean build"
        conda env remove -n "${ENV_NAME}" -y >>"${LOG_DIR}/01_env.log" 2>&1
    fi

    conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y \
        >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    conda activate "${ENV_NAME}" || return 1

    # bedtools is an undeclared dependency: pybedtools is a wrapper and needs the
    # binary on PATH. See debugging.md B8.
    log "installing bedtools (required by pybedtools, not in requirements.txt)"
    conda install -n "${ENV_NAME}" -c bioconda -c conda-forge bedtools -y \
        >>"${LOG_DIR}/01_env.log" 2>&1 || warn "bedtools install failed — stage 1 will fail"

    # A fresh venv's pip build-isolation sandbox does not include setuptools by
    # default, and pybedtools==0.9.1's setup.py needs it: it does `import pkg_resources`
    # before falling back to a hard `sys.exit("...setuptools was not found")`. Recent
    # setuptools (>=81) dropped pkg_resources entirely as part of deprecating
    # easy_install, so even a fresh setuptools install trips this. Pin <81 to keep it.
    log "installing setuptools<81/wheel (pybedtools needs pkg_resources, removed in setuptools>=81)"
    pip install --upgrade pip "setuptools<81" wheel >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    # numpy<2 first, so pip does not resolve to 2.x. pySCENIC_binarization.py calls
    # np.msort, deleted in NumPy 2.0. See debugging.md B2.
    log "pinning numpy<2 (np.msort was removed in NumPy 2.0)"
    pip install "numpy<2" >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    # pybedtools's sdist doesn't declare setuptools in its own build-system requires,
    # so pip's isolated per-package build sandbox is missing it regardless of what's
    # installed in the outer env. --no-build-isolation makes it build against the
    # setuptools already installed above instead of a fresh empty sandbox.
    log "installing pybedtools with build isolation disabled"
    pip install --no-build-isolation "pybedtools==0.9.1" \
        >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    # xgboost==2.1.3's Linux wheel unconditionally declares nvidia-nccl-cu12 (and other
    # multi-hundred-MB CUDA libraries) as dependencies, even though the pipeline only
    # ever trains with params["device"] = "cpu" (modelling_v5.py). Installing with
    # --no-deps skips that multi-GB download; xgboost's actual runtime needs (numpy,
    # scipy) come from requirements.txt regardless. Verified CPU DMatrix training
    # works fine without nvidia-nccl-cu12 present.
    #
    # It has to stay OUT of the requirements.txt install below too: pip's resolver
    # re-examines every requirement in the file even when already satisfied, so an
    # xgboost==2.1.3 line still pulls in nvidia-nccl-cu12 as a dependency of it on the
    # second pass regardless of how xgboost itself got installed.
    log "installing xgboost without CUDA extras (CPU-only pipeline, see debugging.md B2c)"
    pip install --no-deps "xgboost==2.1.3" >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    log "installing requirements.txt (xgboost line excluded, installed separately above)"
    grep -vi '^xgboost' requirements.txt > "${TMPDIR}/requirements_no_xgboost.txt"
    pip install -r "${TMPDIR}/requirements_no_xgboost.txt" \
        >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    # Used by the scripts but absent from requirements.txt.
    log "installing anndata + ctxcore (used but not declared)"
    pip install anndata ctxcore >>"${LOG_DIR}/01_env.log" 2>&1 || return 1

    log "env built — see ${LOG_DIR}/01_env.log"
    return 0
}

# ----------------------------------------------------------------------------------
# Preflight
# ----------------------------------------------------------------------------------

preflight() {
    local problems=0

    rule
    log "preflight"

    # Directories the scripts assume exist but never create. See debugging.md B1.
    for d in models results/human_PBMC_10x_10k data/universal_files; do
        if [[ ! -d "${d}" ]]; then
            log "  creating missing directory: ${d}/"
            mkdir -p "${d}"
        fi
    done

    # Inputs that must be present for stage 1.
    local required=(
        "data/test/pbmc_granulocyte_sorted_10k_atac_peak_annotation_chr4only.tsv"
        "data/test/pbmc_granulocyte_sorted_10k_atac_peaks_motif_matches_chr4only.bed"
        "data/test/pbmc_granulocyte_sorted_10k_atac_peaks_motif_matches_chr4only.tsv"
        "results/human_PBMC_10x_10k/pbmc_granulocyte_sorted_10k_atac_peaks_footprints_chr4only.bw"
        "data/universal_files/Lovering_TF_16_12_22.txt"
        "data/universal_files/overlapping_genes.bed"
        "data/universal_files/all_ensembl_transcripts.csv"
        "data/test/PBMC10k_gex_normalized_log1p_testing.h5ad"
        "data/test/PBMC10k_gene_activity_matrix_testing.h5ad"
        "data/test/PBMC10k_gex_normalized_log1p_ann_testing.h5ad"
        "data/test/TF_PPI_filtered_cliques.pkl"
    )
    for f in "${required[@]}"; do
        if [[ ! -s "${f}" ]]; then
            fail "  missing required input: ${f}"
            problems=$((problems + 1))
        fi
    done

    # Python-side checks, only meaningful once the env is active.
    if command -v python >/dev/null 2>&1; then
        python - <<'PY' 2>&1 | tee -a "${MAIN_LOG}"
import importlib, sys
mods = ["pandas", "numpy", "scipy", "sklearn", "scanpy", "anndata",
        "xgboost", "pyscenic", "ctxcore", "pybedtools", "pyBigWig",
        "pybiomart", "gimmemotifs"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f"{m} ({type(e).__name__})")
print("  python:", sys.version.split()[0])
try:
    import numpy
    print("  numpy :", numpy.__version__, "(msort present:", hasattr(numpy, "msort"), ")")
    if not hasattr(numpy, "msort"):
        print("  WARN: numpy lacks msort — stage 4 binarization will fail (debugging.md B2)")
except Exception:
    pass
print("  missing modules:", ", ".join(missing) if missing else "none")
PY
    fi

    if ! command -v bedtools >/dev/null 2>&1; then
        warn "  bedtools not on PATH — stage 1 pybedtools calls will fail (debugging.md B8)"
        problems=$((problems + 1))
    else
        log "  bedtools: $(bedtools --version 2>&1 | head -1)"
    fi

    log "  disk free here: $(df -h . | awk 'NR==2 {print $4}')"
    log "  preflight problems: ${problems}"
    return 0
}

# ----------------------------------------------------------------------------------
# Gene annotation
# ----------------------------------------------------------------------------------

fetch_annotation() {
    # Stage 1 opens the UNCOMPRESSED .gff3; the README's wget yields .gff3.gz.
    # See debugging.md B8.
    if [[ -s "${GENCODE_GFF}" ]]; then
        log "gencode annotation already present ($(du -h "${GENCODE_GFF}" | cut -f1))"
        return 0
    fi

    if [[ ! -s "${GENCODE_GZ}" ]]; then
        log "downloading GENCODE v38 annotation (~50 MB compressed)"
        wget -q --show-progress -O "${GENCODE_GZ}" "${GENCODE_URL}" \
            >>"${LOG_DIR}/02_annotation.log" 2>&1 || {
            fail "download failed — check network access to ftp.ebi.ac.uk"
            return 1
        }
    fi

    log "decompressing to ${GENCODE_GFF##*/} (stage 1 needs it uncompressed)"
    gunzip -k -f "${GENCODE_GZ}" >>"${LOG_DIR}/02_annotation.log" 2>&1 || return 1
    [[ -s "${GENCODE_GFF}" ]] || { fail "decompression produced nothing"; return 1; }
    return 0
}

# ----------------------------------------------------------------------------------
# Stage runner
# ----------------------------------------------------------------------------------

run_stage() {
    local num="$1" script="$2" label="$3"
    local marker="${STATE_DIR}/stage${num}.done"
    local stage_log="${LOG_DIR}/1${num}_stage${num}_${label}.log"

    if [[ "${num}" -lt "${FROM_STAGE}" || "${num}" -gt "${TO_STAGE}" ]]; then
        log "stage ${num} (${label}): skipped by --from/--to"
        record "stage ${num} ${label}" "SKIPPED (range)" "-"
        return 0
    fi

    if [[ -f "${marker}" ]]; then
        log "stage ${num} (${label}): already completed on $(cat "${marker}") — skipping"
        log "  (use --fresh to force a re-run)"
        record "stage ${num} ${label}" "SKIPPED (done)" "-"
        return 0
    fi

    rule
    log "stage ${num}: ${label}"
    log "  script: ${script}"
    log "  log:    ${stage_log}"

    local start end status
    start=$(date +%s)

    # cwd must be the repo root: every script hardcodes relative paths.
    "${CPU_PREFIX[@]}" python "${script}" >"${stage_log}" 2>&1
    status=$?

    end=$(date +%s)
    local elapsed=$((end - start))

    if [[ ${status} -eq 0 ]]; then
        log "  stage ${num} OK in $(secs_to_hms ${elapsed})"
        date '+%Y-%m-%d %H:%M:%S' > "${marker}"
        record "stage ${num} ${label}" "OK" "$(secs_to_hms ${elapsed})"
        return 0
    else
        fail "  stage ${num} FAILED (exit ${status}) after $(secs_to_hms ${elapsed})"
        fail "  last 25 lines of ${stage_log}:"
        tail -n 25 "${stage_log}" | sed 's/^/      /' | tee -a "${MAIN_LOG}" >&2
        record "stage ${num} ${label}" "FAILED (exit ${status})" "$(secs_to_hms ${elapsed})"
        return 1
    fi
}

# ----------------------------------------------------------------------------------
# Output inspection
# ----------------------------------------------------------------------------------

summarise_outputs() {
    rule
    log "output inventory"

    log "  models/"
    find models -type f -printf '    %-50p %10s bytes\n' 2>/dev/null | tee -a "${MAIN_LOG}"

    log "  results/human_PBMC_10x_10k/ (stage 1 + 2 inputs)"
    find results/human_PBMC_10x_10k -maxdepth 1 -type f \
        -printf '    %-70p %10s bytes\n' 2>/dev/null | tee -a "${MAIN_LOG}"

    log "  per-mode model pickles (stage 3)"
    for d in results/human_PBMC_10x_10k/GRN_test_runs/run_1/model_*/; do
        [[ -d "${d}" ]] || continue
        log "    $(basename "${d}"): $(find "${d}" -type f | wc -l) files"
    done

    log "  networks + regulon activity (stage 4)"
    find results -maxdepth 1 -name '*_regulons.pkl.gz' -o -maxdepth 1 -name '*_interactions.pkl.gz' \
        2>/dev/null | wc -l | xargs -I{} log "    {} network pickles in results/ (see debugging.md D1)"
    find results/human_PBMC_10x_10k/GRN_test_runs/run_1 -maxdepth 1 -name 'regulon_activity_*' \
        2>/dev/null | wc -l | xargs -I{} log "    {} regulon-activity CSVs"
}

# A few cheap assertions against the known-bad behaviours in debugging.md, so the
# morning's first question ("did it actually work?") has an answer in the log.
sanity_checks() {
    rule
    log "sanity checks (see debugging.md for what each one is testing)"

    python - <<'PY' 2>&1 | tee -a "${MAIN_LOG}"
import glob, gzip, os, pickle, sys

def load(p):
    with gzip.open(p, "rb") as fh:
        return pickle.load(fh)

base = "results/human_PBMC_10x_10k/GRN_test_runs/run_1"

# A1: if the stage-3 dicts were shared across modes, a gene that one mode skipped would carry another mode's
# result, i.e. identical importance scores in two modes. Different modes use different predictors, so a fixed
# pipeline gives no identical score dicts. (All modes modelling the same genes is expected and fine.)
print("  [A1] cross-mode contamination of stage-3 score pickles")
modes = ["exp_exp", "act_act", "exp_act", "act_exp",
         "expCOP_exp", "actCOP_act", "expCOP_act", "actCOP_exp"]
scores = {}
for m in modes:
    files = sorted(glob.glob(os.path.join(base, f"model_{m}", "*_scores.pkl")))
    if not files:
        print(f"    {m:12s} no score pickle found")
        continue
    d = {}
    for f in files:
        d.update(load(f))
    scores[m] = d
    print(f"    {m:12s} {len(d):5d} target genes")

names = list(scores)
copies = sum(1 for i, a in enumerate(names) for b in names[i+1:]
             for g in set(scores[a]) & set(scores[b]) if scores[a][g] == scores[b][g])
if len(names) > 1:
    flag = "" if copies == 0 else "  <-- copied results, see debugging.md A1"
    print(f"    -> target genes with identical scores in two modes: {copies}{flag}")

# A4: chunk files are named by their inclusive gene range. Fewer genes than the range is normal when genes
# are skipped (no candidate regulators); see the stage-3 log for the reason per gene.
print("  [A4] genes per stage-3 chunk")
for m in modes[:1]:
    for f in sorted(glob.glob(os.path.join(base, f"model_{m}", "*_scores.pkl"))):
        stem = os.path.basename(f).replace("_scores.pkl", "")
        try:
            lo, hi = int(stem.split("_")[1]), int(stem.split("_")[2])
        except (ValueError, IndexError):
            continue
        print(f"    {os.path.basename(f)}: {len(load(f))} genes modelled, range {lo}-{hi} ({hi - lo + 1} genes)")

# Empty regulons would make the AUCell step meaningless.
print("  [B3] degenerate / empty networks")
nets = sorted(glob.glob("results/model_*_regulons.pkl.gz"))
if not nets:
    print("    no network pickles found (stage 4 did not reach the save step)")
for p in nets:
    try:
        r = load(p)
    except Exception as e:
        print(f"    {os.path.basename(p)}: UNREADABLE ({type(e).__name__})")
        continue
    n_tf = len(r)
    n_edge = sum(len(v) for v in r.values())
    n_self = sum(1 for tf, tgs in r.items() if tf in tgs)
    flag = "  <-- EMPTY" if n_edge == 0 else ""
    flag += f"  <-- {n_self} self-loops, see debugging.md A13" if n_self else ""
    print(f"    {os.path.basename(p):55s} {n_tf:4d} TFs {n_edge:7d} edges{flag}")
PY
}

# ----------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------

OVERALL_START=$(date +%s)

rule
log "GRNforge overnight run"
log "  run id:   ${RUN_ID}"
log "  repo:     ${REPO_ROOT}"
log "  env:      ${ENV_NAME}"
log "  stages:   ${FROM_STAGE}..${TO_STAGE}"
log "  cores:    ${MAX_CORES:-unlimited}$([[ -n "${MAX_CORES}" ]] && echo " (taskset -c 0-$((MAX_CORES - 1)))")"
log "  logs:     ${LOG_DIR}"
log "  host:     $(hostname)"
rule

if ! activate_conda; then
    fail "cannot initialise conda — aborting"
    exit 1
fi

if [[ "${DO_ENV}" -eq 1 ]]; then
    STEP_START=$(date +%s)
    if build_env; then
        record "conda env" "OK" "$(secs_to_hms $(( $(date +%s) - STEP_START )))"
    else
        fail "environment build failed — see ${LOG_DIR}/01_env.log"
        record "conda env" "FAILED" "$(secs_to_hms $(( $(date +%s) - STEP_START )))"
        exit 1
    fi
else
    log "activating existing env '${ENV_NAME}' (--skip-env)"
    conda activate "${ENV_NAME}" || { fail "cannot activate ${ENV_NAME}"; exit 1; }
    record "conda env" "SKIPPED" "-"
fi

log "python: $(command -v python)"

preflight

if [[ "${PREFLIGHT_ONLY}" -eq 1 ]]; then
    log "--preflight given: stopping before stage 1"
    exit 0
fi

# The annotation is only needed by stage 1.
if [[ "${FROM_STAGE}" -le 1 ]]; then
    STEP_START=$(date +%s)
    if fetch_annotation; then
        record "gencode annotation" "OK" "$(secs_to_hms $(( $(date +%s) - STEP_START )))"
    else
        record "gencode annotation" "FAILED" "$(secs_to_hms $(( $(date +%s) - STEP_START )))"
        warn "continuing without annotation — stage 1 will fail"
    fi
fi

# Stages run in order. Each depends on the previous one's on-disk output, so a failure
# short-circuits the rest rather than producing confusing downstream errors.
STAGE_OK=1

run_stage 1 "${S1}" "tfbs_detection"    || STAGE_OK=0
if [[ ${STAGE_OK} -eq 1 ]]; then run_stage 2 "${S2}" "basegrn"        || STAGE_OK=0; else
    warn "skipping stage 2: stage 1 failed"; record "stage 2 basegrn" "SKIPPED (upstream)" "-"; fi
if [[ ${STAGE_OK} -eq 1 ]]; then run_stage 3 "${S3}" "modelling"      || STAGE_OK=0; else
    warn "skipping stage 3: upstream failed"; record "stage 3 modelling" "SKIPPED (upstream)" "-"; fi
if [[ ${STAGE_OK} -eq 1 ]]; then run_stage 4 "${S4}" "postprocessing" || STAGE_OK=0; else
    warn "skipping stage 4: upstream failed"; record "stage 4 postprocessing" "SKIPPED (upstream)" "-"; fi

summarise_outputs
sanity_checks

# ----------------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------------

OVERALL_END=$(date +%s)

rule
log "summary"
for i in "${!STEP_NAMES[@]}"; do
    printf '  %-28s %-22s %s\n' \
        "${STEP_NAMES[$i]}" "${STEP_STATUS[$i]}" "${STEP_TIME[$i]}" | tee -a "${MAIN_LOG}"
done
rule
log "total wall time: $(secs_to_hms $((OVERALL_END - OVERALL_START)))"
log "logs:            ${LOG_DIR}"
log "known issues:    ${REPO_ROOT}/debugging.md"
rule

# Non-zero if anything failed, so a wrapping cron/job scheduler notices.
for s in "${STEP_STATUS[@]}"; do
    [[ "${s}" == FAILED* ]] && exit 1
done
exit 0
