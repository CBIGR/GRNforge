# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

GRNforge is a research pipeline (not a packaged library) for inferring gene regulatory networks (GRNs) from single-cell multiomics data (RNA expression + ATAC chromatin accessibility), combining transcription factor binding site (TFBS) detection, a base-network construction step, and XGBoost-based predictive modelling. There is no `setup.py`/`pyproject.toml`, no test suite, and no linter configured — scripts are run directly as standalone entry points.

## Environment setup

The README's plain `pip install -r requirements.txt` does not produce a working env on a fresh machine. `run_pipeline_overnight.sh` (`build_env`) builds the env in the order that works; reuse that order rather than re-deriving it:

- `numpy<2`, installed first: `pySCENIC_binarization.py` calls `np.msort`, which NumPy 2.0 removed. `requirements.txt` doesn't pin numpy.
- `setuptools<81`, then `pip install --no-build-isolation pybedtools==0.9.1`: its `setup.py` needs `pkg_resources`.
- `pip install --no-deps xgboost==2.1.3`, then the rest of `requirements.txt` with the xgboost line removed. Otherwise the Linux wheel pulls in several GB of CUDA libraries the CPU-only pipeline never uses.
- `anndata` and `ctxcore`: imported but missing from `requirements.txt`.
- The `bedtools` binary (`conda install -c bioconda bedtools`): `pybedtools` only wraps it.

On the HPC host this was set up on, `/tmp` is small and nearly full; set `TMPDIR` to a directory on the repo's filesystem before running conda or pip (the runner uses `.tmp/`).

Optional external tools (not needed when using the bundled test dataset):
- **GimmeMotifs** — motif scanning
- **TOBIAS** — ATAC footprinting
- **EnhLink** — enhancer–target regression

## Running the pipeline

All commands are run from the **repository root** — every script uses paths hardcoded relative to the project root (e.g. `'data/test/'`, `'results/human_PBMC_10x_10k/'`, `'models/'`), not CLI arguments or config files. There's no way to change input/output paths except editing the constants near the top of each script (or its `__main__` block).

```bash
# Step 1 — TFBS detection: motif scanning + footprint scoring + TSS/TFBS-peak annotation
python scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py

# Step 2 — Base eGRN construction (TF-motif-RE-TG dictionary graph), pickled to models/
python scripts/GRNforge/grn_prediction/baseGRN.py

# Step 3 — Predictive modelling: trains XGBoost models for all 8 model modes
python scripts/GRNforge/grn_prediction/modelling_v5.py

# Step 4 — Post-processing: normalize/integrate scores, build final networks, score regulon activity
python scripts/GRNforge/grn_postprocessing/grn_postprocessing.py
```

The bundled test dataset (`data/test/`, a 10k PBMC Multiome subset restricted to chromosome 4, 10 TFs, 100 target genes) runs all four stages without the GimmeMotifs scanner or TOBIAS, because their outputs are provided precomputed. The TOBIAS footprint bigwig lives at `results/human_PBMC_10x_10k/*_footprints_chr4only.bw`: a tracked input inside the otherwise git-ignored `results/`, so don't wipe `results/` wholesale. Stage 1 still imports the `gimmemotifs` Python package (`default_motifs`), and it also needs:

- The GENCODE annotation **uncompressed**: the script opens `data/universal_files/gencode.v38.annotation.gff3`, so `gunzip -k` the README's download:
  ```bash
  wget -P data/universal_files/ https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_38/gencode.v38.annotation.gff3.gz
  gunzip -k data/universal_files/gencode.v38.annotation.gff3.gz
  ```
- Network access to Ensembl BioMart through `pybiomart`. `www.ensembl.org` no longer serves the BioMart registry, and Ensembl's firewall rejects the default `python-requests` User-Agent. The script works around both with a mirror host, `mart._host` forced to that mirror, and a User-Agent patch on `requests.get`. `requests_cache` keeps responses in `.pybiomart.sqlite` at the repo root.

### Unattended / resumable runs

`run_pipeline_overnight.sh`, run from the repo root, runs stages 1–4 in order. It writes one log per stage under `logs/<timestamp>/` and marks completed stages in `logs/.state/stageN.done`, so a re-run resumes after the last completed stage:

```bash
./run_pipeline_overnight.sh --skip-env      # reuse existing grnforge_env (default rebuilds it from scratch)
./run_pipeline_overnight.sh --only 4        # run a single stage
./run_pipeline_overnight.sh --from 3        # resume from a stage
./run_pipeline_overnight.sh --fresh         # clear done-markers first (required to re-run a stage that already succeeded)
./run_pipeline_overnight.sh --preflight     # check inputs/imports/bedtools only
./run_pipeline_overnight.sh --max-cores 4   # taskset-pin everything (xgboost's nthread=-1 ignores OMP_NUM_THREADS)
```

It also exports `PYTHONHASHSEED=0`, which keeps set-iteration-dependent gene order stable, and sets the BLAS thread counts to 1, which prevents fork deadlocks in stage 4's `multiprocessing.Pool`. Set both yourself when running a stage by hand. The full test-dataset run takes about 9 minutes, most of it in stage 3 (~5 min) and stage 4 (~3 min).

### Validating changes

There is no automated test suite: "test dataset" means the bundled biological data, not software tests. To validate a change, run the affected stage and every stage after it on the test dataset, then inspect the outputs. The runner's `sanity_checks` block prints the number of target genes per mode, the number of genes per chunk, and the number of TFs and edges per network. Comparing that block before and after a change is the quickest regression check.

## Architecture

The pipeline flows through four stages, each consuming the previous stage's on-disk outputs (mostly pickles, some CSV/BED). There is no orchestration/workflow layer (no Snakemake/Nextflow) — the four scripts are meant to be run sequentially by hand.

### 1. `scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py`
Prepares three inputs consumed by stage 2:
- A TF→motif mapping pickle (from GimmeMotifs default motifs)
- Peaks annotated with TOBIAS footprint scores (mean/sum/max) via `pyBigWig`
- TSS annotation of the genome (via `pybiomart`/Ensembl) intersected with peaks using `pybedtools`, producing `TSS_annotated_peaks.bed` and `TFBS_to_peak.bed`

### 2. `scripts/GRNforge/grn_prediction/baseGRN.py`
Defines the core data structure, `EnhancerGRN`. It builds a 5-layer bipartite graph as a set of **paired forward/inverse Python dicts** (not a graph library) connecting:

```
TF <-> TFBS(motif) <-> RE(peak) <-> TG
```

i.e. `tf_tfbs_map`/`tfbs_tf_map`, `tfbs_re_map`/`re_tfbs_map`, `tf_re_map`/`re_tf_map`, `tg_re_map`/`re_tg_map`, `tf_tg_map`/`tg_tf_map`. Methods must be called in order (`create_tf_tfbs_map` → `create_tfbs_re_map` → `create_tf_re_map` → `create_re_tg_map` → `create_tf_tg_map`) since each builds on maps created by the previous one. `create_re_tg_map` takes a TSS distance threshold — this is the main tunable parameter controlling RE–TG linkage distance and is re-run at multiple thresholds in postprocessing (see below). The resulting object is pickled to `models/baseGRN_500k.pickle`; `TF_motif_data` is nulled out before pickling since it depends on a Cell Oracle-related object that doesn't survive reload.

`baseGRN.py` is imported as a plain module (`from baseGRN import EnhancerGRN`) by both other stages — this only works because Python auto-adds a script's own directory to `sys.path`, so `modelling_v5.py` relies on being invoked directly (`python .../modelling_v5.py`), and `grn_postprocessing.py` explicitly appends `../grn_prediction` to `sys.path` since it lives in a sibling directory.

### 3. `scripts/GRNforge/grn_prediction/modelling_v5.py`
Loads the pickled `EnhancerGRN` plus expression (`h5ad`) and gene-activity (`h5ad`) AnnData objects, then trains one XGBoost model **per target gene, per model mode**, using `base_eGRN.tg_tf_map[target]` to restrict predictors to genes with a plausible regulatory path to that target (this is what makes it different from naive all-vs-all regression, e.g. SCENIC). The `ModelGRN` class wraps train/test split, k-fold CV training (`trainModelCV`), and importance-score extraction/averaging across folds.

Eight model modes (`predictor_omics ⇒ target_omics`), all trained in a single run of the `__main__` block:

| Mode | Predictor → Target |
|---|---|
| `exp_exp` | TF expression → TG expression |
| `act_act` | TF accessibility → TG accessibility |
| `exp_act` | TF expression → TG accessibility |
| `act_exp` | TF accessibility → TG expression |
| `expCOP_exp`, `actCOP_exp`, `expCOP_act`, `actCOP_act` | Same as above but predictors are collapsed TF-complex ("clique") features (`getTargetAndPredictorExpressionWithCliques`, using `data/test/TF_PPI_filtered_cliques.pkl`) instead of individual TFs |

Target genes are processed in chunks of 1000 (`step`), and results (importance scores, rank deviation, eval curves, predictive performance) are pickled per-chunk per-mode under `results/.../GRN_test_runs/run_1/model_<mode>/`, gzip-compressed. This chunking/pickling scheme is what stage 4 reassembles.

### 4. `scripts/GRNforge/grn_postprocessing/grn_postprocessing.py`
Reassembles the chunked pickles per model mode, then:
1. Recomputes `re_tg_map`/`tf_tg_map` on the loaded `base_eGRN` at multiple TSS thresholds (500k down to 2.5k) to get candidate-interaction sets per distance cutoff — used later purely as an edge filter, not to retrain models.
2. Normalizes importance scores per target gene (`normalizeImportanceScores`, sum-of-top-k scaling) and rescales by model predictive performance (`normalizeForModelPerformance`, MAE/mean ratio).
3. For TF-complex ("COP") modes, splits complex scores back onto individual member TFs (`delineateComplexScores`).
4. Builds a fixed-size, minimum-regulon-size-respecting network per model mode via `makeCustomNetwork` (greedy fill by score, backfilled to hit the edge-count target while respecting `minimum_regulon_size`).
5. Integrates across the 8 per-mode networks into combined networks via `rankIntegration`, supporting several combination strategies (`maxrank`, `meanrank`, `minrank`, `medianrank`, `boostrank`, `sumrank`, `supportrank`, `PCA`).
6. Scores regulon activity per cell with `pyscenic`'s `aucell`/`derive_auc_threshold`, then binarizes with `pySCENIC_binarization.binarize` (a vendored copy of the Hartigan dip-test binarization code, in `pySCENIC_binarization.py`).
7. Also applies a "blacklist" of overlapping-gene-body interactions (`data/universal_files/overlapping_genes.bed`) to `act_act`/`actCOP_act` networks, since ATAC gene-activity signal from overlapping gene bodies can create spurious correlations.

Outputs and side effects:
- The 32 per-mode network pickles (`model_<mode>_<n_edges/1000>k_{regulons,interactions,binary,weighted}.pkl.gz`) and `all_interactions_to_keep_per_TSS_thresold.pkl` go to the **`results/` root**, not the run folder. Their names omit `run_name`, so two runs with the same `n_edges` overwrite each other. The misspelled `thresold` is load-bearing, because the file is read back by that name.
- The regulon-activity CSVs (`regulon_activity_AUCell<sample>...csv`) go to `results/human_PBMC_10x_10k/GRN_test_runs/run_1/`.
- Every run rewrites `data/universal_files/protein_coding_genes.txt`, a **tracked** file, from an unordered set. After each run it shows as modified in git with only its line order changed; don't commit that.
- `binarize(..., method="hdt")` near the end of the script prints no progress and can run long enough to look hung. Run `ps -eLf | grep python`: busy workers are just slow, idle workers mean a fork deadlock.

Also depends on `prepareCollecTRIGoldStandard`/`intersect_pf` helpers for benchmarking inferred networks against the CollecTRI gold-standard TF-target database (used in evaluation notebooks, not in the `__main__` pipeline run).

## Repository layout

```
data/
  universal_files/     dataset-independent reference files (TF list, gene annotation, blacklist)
  test/                bundled PBMC10k chr4-only test dataset (h5ad matrices, precomputed motif/footprint files)
models/                pickled EnhancerGRN base networks
results/               pipeline outputs, organized per dataset (e.g. results/human_PBMC_10x_10k/)
scripts/GRNforge/
  tfbs_detection/
  grn_prediction/       baseGRN.py, modelling_v5.py
  grn_postprocessing/   grn_postprocessing.py, pySCENIC_binarization.py
```

Each `scripts/GRNforge/*/` subdirectory also contains a `.ipynb_checkpoints/` folder with older/experimental notebook and script versions (e.g. `modelling_v3`, `modelling_v4`, individual per-mode `.py`/`.pbs` scripts) — these are historical artifacts, not part of the current pipeline; prefer the top-level `.py` files documented above.

## Things to know when editing

- Scripts assume they are run with **cwd = repo root**; moving a script or changing its invocation directory breaks its relative-path constants and (for `modelling_v5.py`) the `from baseGRN import EnhancerGRN` import.
- Most configuration (file paths, thresholds like `TSS_threshold_up/down`, `n_edges`, `min_reg_size`, XGBoost `params`) lives as **hardcoded constants inside `__main__` blocks**, not as CLI flags — expect to edit the script directly to change a run's parameters.
- Data interchange between stages is via `pickle`/`gzip`-pickled Python dicts and pandas objects, not a schema-checked format — when changing a stage's output structure, check every downstream consumer of that pickle.
- `EnhancerGRN`'s map-building methods have an implicit call order dependency (each depends on dicts populated by an earlier method); `create_tf_re_map` explicitly checks and errors if run out of order, but others don't.
- `run_name` is defined separately in stage 3 (`'run_1/'`) and stage 4 (`'run_1'`), and the two must be changed together.
- `baseGRN.py` writes `models/baseGRN_500k.pickle` without creating `models/`, so on a fresh clone stage 2 fails at the very end. Create the directory first; the runner's preflight does.
- Several functions read module-level globals that are only set in `__main__`, not their own arguments: `getTargetAndPredictorExpression` uses `target`, `load_TF_list` uses `Lovering_TF_list`. Calling them from a notebook or another module silently uses stale or missing values.

## Known correctness bugs

`debugging.md` (repo root) catalogues the known defects with line references and proposed fixes. Each is labelled A (silently wrong results), B (crash risk), C (stage 4 stall), D (output layout), E (performance) or F (minor), and the file ends with a suggested fix order. Read it before changing stages 2–4 or interpreting their output. Unfixed at the time of writing, all with real effects on results:

- **A1:** In `modelling_v5.py`, the four `TG_models_exp_exp_*` result dicts are created once, before the `for model_mode` loop, and are never reset. Every mode's pickles therefore include earlier modes' results, which also makes the order of `model_modes` matter. The runner's sanity check shows this as identical target-gene sets across modes.
- **A2:** `getTargetAndPredictorExpression` calls `.remove()` on `base_eGRN.tg_tf_map[...]` directly, not on a copy, which changes the base GRN for every later mode.
- **A3:** In `baseGRN.create_tf_re_map`, the line `set.union(...)` throws away its result and the first assignment shares the set object. Each TF therefore keeps only the REs of the first motif seen. Fixing this changes the base GRN, so stages 3–4 must be re-run.
- **A4:** `chunk_end = i + step - 1` combined with exclusive slicing drops one gene per chunk.
