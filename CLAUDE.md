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

All commands are run from the **repository root**. Every script's default paths are relative to it and point at the bundled test dataset (e.g. `'data/test/'`, `'results/human_PBMC_10x_10k/'`, `'models/'`). To run another dataset, set `GRNFORGE_CONFIG` to a JSON file that overrides the input and output paths of stages 2–4; `scripts/GRNforge/grn_prediction/run_config.py` lists the keys. Keep that file next to the run's outputs, and don't commit configs with VSC paths, because the repository is public. Parameters such as `n_edges` and the XGBoost `params` are still constants in the `__main__` blocks.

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

It also exports `PYTHONHASHSEED=0` and sets the BLAS thread counts to 1, which prevents fork deadlocks in the `multiprocessing` pools of stages 3 and 4. Set the thread counts yourself when running a stage by hand. The outputs no longer depend on the hash seed (only the internal order of the base-GRN pickle's dicts and sets does). With `--max-cores 4`, stages 2–4 on the test dataset take about 1m20s: stage 2 ~3 s, stage 3 ~60 s, stage 4 ~14 s.

### On the UGent VSC

`hpc/run_stages.slurm` runs stages 2–4, or a subset, for one dataset from a clone of this repository, with the 2023a modules `Single-cell-python-bundle`, `XGBoost/2.1.3-gfbf-2023a` and `pySCENIC`, plus `GimmeMotifs` where the cluster has it. GimmeMotifs is only needed to unpickle stage 1's motif mapping, which holds gimmemotifs `Motif` objects. A copy with `str(motif)` keys, in the same order, gives identical stage-2 maps without it. `STAGES="check"` prints the shape and value range of the config's input matrices. Submit it from the clone's root:

```bash
sbatch -M doduo --cpus-per-task=N --mem=XG --time=HH:MM:SS --output=<run folder>/logs/%x_%j.out \
       --export=ALL,GRNFORGE_CONFIG=<run folder>/config.json,STAGES="2 3 4" hpc/run_stages.slurm
```

The job unsets `OMP_PROC_BIND`, which the VSC sets. Without that, OpenMP pins the process and every forked worker to one core. Stage 3 uses every core in the allocation. With `"resume": true` in the config, stage 3 skips finished chunks, so a job that hits its walltime can be resubmitted with `STAGES="3 4"`. skiddo has no `XGBoost/2.1.3-gfbf-2023a` module (checked 10 Dec 2026); doduo and shinx do.

### Validating changes

There is no automated test suite: "test dataset" means the bundled biological data, not software tests. To validate a change, run the affected stage and every stage after it on the test dataset, then inspect the outputs. The runner's `sanity_checks` block prints:
- the number of target genes per mode;
- the number of genes with identical scores in two modes (should be 0, see A1);
- the genes per chunk;
- the TFs, edges and self-loops per network (self-loops should be 0, see A13).

Comparing that block before and after a change is the quickest regression check. For a change meant to leave results unchanged (a refactor or speed-up), copy `models/`, the stage-3 pickles and the stage-4 outputs before and after the change, then deep-compare them. Pickles load as dicts/sets/DataFrames, so compare those; the CSVs can be compared byte for byte. The gzip headers carry timestamps, so the `.pkl.gz` files themselves always differ.

Record each change in `CHANGELOG.md`: what changed, why, whether it changes results, and how it was checked.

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

`fitTarget` trains each target gene in a `multiprocessing.Pool`, with one worker per CPU core in the process's affinity mask (`n_workers`; `--max-cores` limits it). All modes and chunks go through the pool as one ordered stream, and each chunk's pickles are written once its last result arrives. Each worker runs single-threaded XGBoost. On CPU, XGBoost gives bit-identical models for any thread count, and results come back in gene order, so the pickles match a serial run. Only the last cross-validation fold evaluates the training set, because `xgb.train` keeps only the last fold's learning curves in `evals_result`. Features are read through `FeatureMatrix`, which slices columns of a CSC copy of the matrix and caches the clique sums. Cross-modality modes use an expression/activity pair restricted to the shared cells and aligned row by row; same-modality modes use all cells of their modality.

### 4. `scripts/GRNforge/grn_postprocessing/grn_postprocessing.py`
Reassembles the chunked pickles per model mode, then:
1. Recomputes `re_tg_map`/`tf_tg_map` on the loaded `base_eGRN` at multiple TSS thresholds (500k down to 2.5k) to get candidate-interaction sets per distance cutoff — used later purely as an edge filter, not to retrain models.
2. Normalizes importance scores per target gene (`normalizeImportanceScores`, sum-of-top-k scaling) and rescales by model predictive performance (`normalizeForModelPerformance`, MAE/mean ratio).
3. For TF-complex ("COP") modes, splits complex scores back onto individual member TFs (`delineateComplexScores`).
4. Builds a fixed-size, minimum-regulon-size-respecting network per model mode via `makeCustomNetwork` (greedy fill by score, backfilled to hit the edge-count target while respecting `minimum_regulon_size`).
5. Integrates across the 8 per-mode networks into combined networks via `rankIntegration`, supporting several combination strategies (`maxrank`, `meanrank`, `minrank`, `medianrank`, `boostrank`, `sumrank`, `supportrank`, `PCA`).
6. Scores regulon activity per cell with `pyscenic`'s `create_rankings` (once) and `aucell4r` (per network), on the expression matrix for every network, then binarizes with `pySCENIC_binarization.binarize` (a vendored copy of the Hartigan dip-test binarization code, in `pySCENIC_binarization.py`). Its hull and its 1,000 null-distribution dips per regulon are numba-compiled (`_gcm_numba`, `_dips_numba`). They use the same floating-point operations as the Python `dip_fn`, so results are bit-identical, and a change to `dip_fn` must be mirrored there. The AUC kernel is numba-compiled once in the main process before the AUCell workers fork. Otherwise each worker recompiles it on every call, which made AUCell ~10x slower.
7. Also applies a "blacklist" of overlapping-gene-body interactions (`data/universal_files/overlapping_genes.bed`) to `act_act`/`actCOP_act` networks, since ATAC gene-activity signal from overlapping gene bodies can create spurious correlations.

Outputs and side effects:
- The 32 per-mode network pickles (`model_<mode>_<n_edges/1000>k_{regulons,interactions,binary,weighted}.pkl.gz`) and `all_interactions_to_keep_per_TSS_thresold.pkl` go to the **`results/` root**, not the run folder. Their names omit `run_name`, so two runs with the same `n_edges` overwrite each other. The misspelled `thresold` is load-bearing, because the file is read back by that name.
- The regulon-activity CSVs (`regulon_activity_AUCell<sample>...csv`) and the per-network thresholds (`threshold_<sample>.csv`) go to `results/human_PBMC_10x_10k/GRN_test_runs/run_1/`.
- `data/universal_files/protein_coding_genes.txt` is a **tracked** file that the script rewrites only when its gene set changes. If it does show as modified with only its line order changed, don't commit that.
- `binarize(..., method="hdt")` near the end of the script prints a progress bar at most every 30 s. If the bar stops moving, run `ps -eLf | grep python`: busy workers are just slow, idle workers mean a fork deadlock.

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
- Parameters (thresholds like `TSS_threshold_up/down`, `n_edges`, `min_reg_size`, XGBoost `params`) live as **hardcoded constants inside `__main__` blocks**, not as CLI flags. Expect to edit the script directly to change them. Input and output paths can be set per run through `GRNFORGE_CONFIG` (see above). A new path setting has to be added to `KNOWN_KEYS` in `run_config.py`.
- Data interchange between stages is via `pickle`/`gzip`-pickled Python dicts and pandas objects, not a schema-checked format — when changing a stage's output structure, check every downstream consumer of that pickle.
- `EnhancerGRN`'s map-building methods have an implicit call order dependency (each depends on dicts populated by an earlier method); `create_tf_re_map` explicitly checks and errors if run out of order, but others don't.
- `run_name` defaults to `'run_1'` in stages 3 and 4. Set it through the config's `run_name` (one value for both) rather than in the scripts, where it is defined separately and the two would have to be changed together.
- The base-GRN pickle refers to its class as `__main__.EnhancerGRN`, because stage 2 runs `baseGRN.py` as a script. It only unpickles where `EnhancerGRN` is importable from `__main__`, which is why stages 3 and 4 do `from baseGRN import EnhancerGRN`. Under `python -m cProfile` it fails; profile through `runpy.run_path(script, run_name='__main__')` instead.
- `modelling_v5.py` starts its worker pool before training any model, so the workers never inherit an OpenMP thread pool the parent has used. Keep it that way when editing.

## Known correctness bugs

`debugging.md` (repo root) catalogues the known defects with line references and proposed fixes. Each is labelled A (silently wrong results), B (crash risk), C (stage 4 stall), D (output layout), E (performance) or F (minor). Its "Status" section (10 Dec 2026) lists what has been fixed and how; the item descriptions below it, and their line references, describe the code before the fixes. Read it before changing stages 2–4 or interpreting their output.

Still open, because they need a decision rather than a code fix:
- **A10:** every network, including the gene-activity ones, is scored with AUCell on the expression matrix.
- **A9 (second half):** `normalizeForModelPerformance` gives the worst model of each mode weight 0.
- **A11:** `min_target_sum` in `modelling_v5.py` is `None` (no filter); the old `sum(y) < 500` check never skipped anything.
- **A13:** `clique_member_rule` is `'any'`; `'all'` is the stricter alternative.

Networks made before 10 Dec 2026, including Thu's 7 Dec PBMC run, come from the old code. The fixes, mainly A3, change them substantially.
