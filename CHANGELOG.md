# Changelog

Changes to the pipeline scripts, newest first. Each entry says what changed, why, and whether it
changes results. Item codes (A3, B1, ...) refer to [debugging.md](debugging.md), which describes
each defect in full, with line references to the code before the fix.

## 2026-12-10: running other datasets and on the VSC

To re-run the fixed pipeline on the PBMC and cerebellum datasets on the UGent VSC. Without the new setting
nothing changes: on the test dataset all outputs are identical to before.

- **Per-dataset settings without editing the scripts.**
  - What: stages 2-4 read an optional JSON file named by `GRNFORGE_CONFIG`
    (`scripts/GRNforge/grn_prediction/run_config.py` lists the keys). It overrides their input and
    output paths, and stage 4's AUCell and binarisation worker counts. Unknown keys are an error.
  - Why: the paths were hardcoded for the test dataset. Running another dataset meant editing the
    scripts, so two datasets could not run from one clone, and the run left no record of its settings.
  - The config file is meant to live next to the run's outputs.
- **Stage 3 can resume.** With `"resume": true` in the config it skips chunks whose output is
  complete, so a job that hits its walltime can be resubmitted unchanged. Chunk pickles are now written
  atomically (to a temporary file, then renamed). Before, a job killed while writing left a truncated
  pickle: Thu's 7 Dec PBMC run has one, `act_act/model_11000_11999_scores.pkl`.
- **Stage 4** builds the stage-3 folder path with `os.path.join`, so an absolute path in the config works.
- **`hpc/run_stages.slurm`** runs stages 2-4, or a subset, for one dataset on the VSC, with the 2023a
  modules and `OMP_PROC_BIND` unset. The VSC sets that variable, which pins OpenMP programs and their
  forked workers to one core. GimmeMotifs is loaded only where the cluster has it; donphan does not.
  A `check` stage prints the input matrices' shapes and value ranges.
- Checked on the test dataset: without a config, 131 of 131 outputs are identical to before. With a
  config that moves every input and output to absolute paths, all outputs are identical. With
  `resume`, a re-run skips all 8 chunks. After one chunk is deleted, it redoes only that chunk, with
  identical output.

## 2026-12-10: bug fixes and speed-ups in stages 2-4

On branch `pipeline-runner-and-docs`, on top of 2870d3a. Stage 1 (`filter_peak_and_find_motifs.py`)
is unchanged.

- **The fixes change results.** On the test dataset the per-mode networks grow from 150-200 to
  430-460 edges, mostly through A3, and share 33-44% of their edges with the old ones. Networks
  made before this date, including Thu's 7 Dec 2026 PBMC run, come from the old code.
- **The speed-ups do not.** With and without them, every output of stages 2-4 is bit-identical.
  Stages 2-4 on the test dataset with 4 cores went from 6m22s to 1m20s.
- **Some items need a decision, not a fix**, and are unchanged: A9 (second half), A10, A11, A13
  (`any` vs `all`), D1, D4, D5. See "Still open" in the Status section of debugging.md.

### Fixes that change results

| item | file | change | why |
|---|---|---|---|
| A3 | `baseGRN.py` | `create_tf_re_map` copies a motif's RE set on first insert and adds the TF's other motifs with `update()`. Same for `re_tf_map`. | It stored the motif's own set object, then called `.union()` and discarded the result, so each TF kept only its first motif's REs. |
| A1 | `modelling_v5.py` | The four result dicts are created fresh for every mode and chunk. | They were created once, so every pickle also held the earlier modes' genes, and a gene that one mode skipped carried another mode's result. |
| A2, B6 | `modelling_v5.py` | `getTargetAndPredictorExpression` works on a copy of the candidate regulators and uses its `targets` argument. | It removed the target from `base_eGRN.tg_tf_map` in place, which changed the candidates of every later mode, and it read the global `target`. |
| A4 | `modelling_v5.py` | Chunks are sliced to `chunk_end + 1`. | The slice end is exclusive: one gene per chunk was never modelled, including the dataset's last gene. |
| A5 | all three | Overlapping genes, singlets, clique members, the interactions in `rankIntegration` and the target genes in `makePandasNetwork` are sorted. | Their order came from set iteration, which depends on the per-process hash seed. Feature order and tie-breaking therefore differed between runs. Outputs are now the same for any `PYTHONHASHSEED`. |
| A7 | `grn_postprocessing.py` | `delineateComplexScores` stores single-TF scores under `TF`. | It stored them under `i`, a stale loop variable from the complex branch. |
| A8 | `grn_postprocessing.py` | The overlapping-gene blacklist is applied to a copy of the TSS filter, for `act_act` and `actCOP_act` only. | `difference_update()` removed it from the shared filter, so every model after `act_act` was blacklisted too. |
| A9 | both | `normalizeForModelPerformance` weights by the held-out (cross-validation) MAE: `score_type=2`, now the default and actually read. Stage 3 stores the real standard deviations. | It weighted by the training MAE, which rewards overfitting, and ignored `score_type`. Stage 3 wrote the mean MAE into the std fields. |
| A12 | `modelling_v5.py` | Cross-modality modes use one expression/activity pair, restricted to the shared cells and aligned row by row (asserted), and built once. Same-modality modes use all cells of their modality. | The objects were re-subset inside the loop, so `act_act` and `actCOP_act` ran on the shrunken shared-cell subset. The row alignment of X and y was never checked. |
| A13 | `modelling_v5.py`, `grn_postprocessing.py` | Per target, a clique is used only if it does not contain the target and at least one member is a candidate regulator (`clique_member_rule='any'`). Candidates that no clique feature covers become single-TF features. `makeCustomNetwork` drops `TF == TG` edges. | Every clique was used for every target, including cliques containing the target itself, so the target's own signal was among its predictors. |
| A14 | `grn_postprocessing.py` | PCA integration logs PC1's explained variance and its correlation with the mean score. Below \|r\| = 0.5 (`pca_min_abs_corr`) it warns and falls back to `meanrank`. On the test data both PCA networks fall back. | PC1 could be unrelated to the cross-mode consensus (r = -0.09 for `PCA_2` in the 7 Dec PBMC run) without any warning. |
| F | `grn_postprocessing.py` | `rankIntegration` takes the top-n edges by score, ties broken by interaction name. | It kept only edges strictly above the score at position n, which dropped every edge tied at the cut-off, and rank scores tie a lot. |

### Fixes that do not change results on the test data

| item | file | change | why |
|---|---|---|---|
| A6 | `grn_postprocessing.py` | `normalizeImportanceScores` and `normalizeForModelPerformance` build new dicts. COP modes pass the normalised scores to `delineateComplexScores` explicitly. | Their shallow copy wrote through into the caller's raw scores. The values do not change: the COP step already received the overwritten, normalised scores. |
| A11 | `modelling_v5.py` | The `sum(y) < 500` check is replaced by an explicit `min_target_sum`, default `None` (no filter). | The old check printed "skip" but never skipped. `None` keeps what the pipeline actually did. Setting 500 would skip 15 of the 100 expression targets in the test data. |
| B1 | `baseGRN.py` | Creates `models/` before writing the pickle. | Stage 2 failed on a fresh checkout. |
| B2 | `pySCENIC_binarization.py` | `np.msort(x)` replaced by the identical `np.sort(x, axis=0)`. | NumPy 2.0 removed `np.msort`. |
| B3 | `grn_postprocessing.py` | An empty filtered network returns an empty network with a warning. | It raised `IndexError`. |
| B4 | `grn_postprocessing.py` | `rankIntegration(verbose=True)` prints the right variable. | `NameError`. |
| B5 | `modelling_v5.py` | `ModelGRN.cleanup()` uses no globals. | `NameError`. |
| B7 | `baseGRN.py` | A missing (NaN) TSS fails the distance filter. | The filter list came out shorter than the table, and assigning it raised. |
| D2 | `grn_postprocessing.py` | One threshold file per network: `threshold_<network>.csv` in the run folder. | All 16 networks wrote to the same `threshold.csv`, so only the last survived. |
| D3 | `grn_postprocessing.py` | The tracked `data/universal_files/protein_coding_genes.txt` is rewritten only when its gene set changes. | Every run reordered it, which showed up as a git change. |
| D6 | `modelling_v5.py` | `except Exception as e`, printing `repr(e)`. | A bare `except:` hid the cause, and also caught `KeyboardInterrupt`. |
| F | `baseGRN.py` | `load_TF_list` reads its `path` argument. | It read the global `Lovering_TF_list`, defined only when run as a script. |
| - | `grn_postprocessing.py` | Imports `scipy.stats.hypergeom`. | `calculate_hypergeometric_probability` used it without importing it (`NameError`). Not called by the pipeline itself. |

### Speed-ups (output unchanged)

The fixes add work: more edges, all cells in the same-modality modes, more features per COP model.
So the speed-ups are measured against the fixed code. Test dataset, `--max-cores 4`, wall time:

| | stage 2 | stage 3 | stage 4 | stages 2-4 |
|---|---|---|---|---|
| original code (2870d3a) | 9 s | 3m23s | 1m56s | 5m30s |
| with the fixes | 10 s | 4m13s | 1m57s | 6m22s |
| + first round of speed-ups | 2 s | 1m16s | 22 s | 1m42s |
| + second round | 3 s | 1m01s | 14 s | 1m20s |

Stage 3 scales with the number of cores, so on a full node the gain is larger.

**First round**

- Stage 2 (`baseGRN.py`):
  - `create_tfbs_re_map` and `create_re_tg_map` build their keys column-wise, and compute the TSS
    distance filter with numpy, instead of `iterrows()`.
  - `create_tf_tg_map` collects each TF's target genes with `dict.fromkeys`, which keeps the same
    insertion order.
  - These methods are ~25x faster. Stage 4 re-runs two of them at 7 TSS thresholds, so it gains
    too. The set-filling order is kept, so even the base-GRN pickle is identical.
- Stage 3 (`modelling_v5.py`):
  - Target genes are trained in a process pool, with single-threaded XGBoost in each worker.
    XGBoost's CPU training is bit-identical for any thread count, checked over 362 models.
    Results come back in gene order.
  - Feature columns are read from a CSC copy of the matrix (`FeatureMatrix`) instead of an AnnData
    view per call. Clique sums and per-gene "has signal" flags are cached.
  - Cliques are loaded once, not once per COP chunk.
- Stage 4 (`grn_postprocessing.py`):
  - AUCell ranks the expression matrix once: `aucell` is `create_rankings` + `aucell4r`, and the
    ranking was redone for each of the 16 networks.
  - AUCell's numba kernel is compiled once, before the workers fork. Before, each of the 4
    workers recompiled it on every call, which took ~10x longer than the scoring.
  - Inputs that nothing used are no longer loaded or built: the eval and rank-deviation pickles,
    the dense activity matrix, `derive_auc_threshold` and some dead code.
  - Dropout is counted without building `X == 0`.
  - `makePandasNetwork` uses list comprehensions.
- Binarisation (`pySCENIC_binarization.py`, the step that used to look like a stall, item C):
  - The dip test uses `np.unique` instead of `Counter` + sort.
  - The convex-hull helper `_gcm_` is numba-compiled.
  - The AUC matrix goes to each worker once instead of with every task.
  - A progress bar prints at most every 30 s.

**Second round**

- Binarisation: the 1,000 null-distribution dips per regulon run in one numba-compiled loop
  (`_dips_numba`), with the same floating-point operations as `dip_fn`. Where `dip_fn` would
  raise, it falls back to `dip_fn`. Binarisation CPU time on the test data went from 22 s to 2 s;
  at genome scale this is the step that matters most.
- Stage 3:
  - The training-set learning curve is only computed in the last cross-validation fold.
    `xgb.train` copies each fold's curves into `evals_result`, so only the last fold's were kept.
    The other 9 folds evaluated the training set every round for nothing. Early stopping watches
    the held-out fold ("eval") in every fold, so the models do not change. About 14% less
    training time.
  - All modes and chunks go through the pool as one stream, so workers do not wait at the end
    of each chunk.
- Unused imports removed from `baseGRN.py` (seaborn, matplotlib) and `modelling_v5.py` (seaborn,
  matplotlib, scanpy): about 0.3 s less start-up for each. `grn_postprocessing.py` keeps its imports,
  because the evaluation notebooks import from it as a library.

**Considered, not done:** ctxcore compiles AUCell's kernel without numba's on-disk cache, which
costs 3.7 s per stage-4 run. Fixing that means patching ctxcore at runtime. Most of the rest of
stage 3 is XGBoost's own training loop: 88% of worker time.

### How it was checked

- **Fixes:** stages 2-4 were run on the test dataset and the runner's sanity block was compared
  before and after: no genes with identical scores in two modes, no self-loops, full chunks.
- **Speed-ups:** all 131 outputs of stages 2-4 were saved before and after each round, then
  deep-compared. These are the base-GRN pickle, the stage-3 chunk pickles, the network pickles,
  and the AUCell, threshold and signature files.
  - Pickles were compared including dict and set order, types and float bits; CSV and TSV files
    byte for byte.
  - Result: 0 differences.
- **Component tests:**
  - compiled hull and null dips against the original on 382,400 random rows, plus 40 end-to-end
    dip tests;
  - XGBoost thread-count determinism on 362 models;
  - feature extraction against AnnData slicing on 1,212 calls.
- **Hash-seed independence:** runs with `PYTHONHASHSEED` 0 and 123 give identical outputs, apart
  from the internal order of the base-GRN pickle's dicts and sets.

### Documentation and tooling

- `run_pipeline_overnight.sh`: the sanity block counts genes with identical scores in two modes
  (A1, expect 0), genes per chunk (A4) and self-loops per network (A13, expect 0).
- `debugging.md`: a Status section lists each item as fixed or open.
- `CLAUDE.md`: updated for the new behaviour, timings and validation workflow.
- This file.
