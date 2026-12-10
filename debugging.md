# GRNforge — debugging notes

Findings from a static read of the four pipeline scripts (`filter_peak_and_find_motifs.py`,
`baseGRN.py`, `modelling_v5.py`, `grn_postprocessing.py`) plus the vendored
`pySCENIC_binarization.py`.

Everything below was found by reading code, not by running it, except **A13**, **A14** and
section **G**, which were checked against a real full-PBMC run (Thu's, 7 Dec 2026). Items marked
**[verify]** depend on data properties I could not check without an environment. Line
references are to the current `main` (3426ab5).

Ordered by how badly they affect results, not by how hard they are to fix.

---

## Status (10 Dec 2026)

Most items below are now fixed in the scripts. The sections after this one keep the original
description, and their line references point to the code **before** the fixes (3426ab5).
Each fix was checked by running stages 2-4 on the bundled test dataset; the speed-ups were
checked separately to give bit-identical output (see the end of this section).

| item | fix |
|---|---|
| A1 | The four result dicts are re-created for every chunk, so each pickle holds only its own mode and chunk. |
| A2, B6 | `getTargetAndPredictorExpression` works on a copy of the candidate set and uses its `targets` argument. |
| A3 | `create_tf_re_map` copies the set on first insert and `update()`s it afterwards, for `tf_re_map` and `re_tf_map`. |
| A4 | Chunks are sliced to `chunk_end + 1`. |
| A5 | Overlapping genes, singlets and clique members are sorted. `rankIntegration` iterates interactions in sorted order, and `makePandasNetwork` sorts its target genes. Checked: runs with `PYTHONHASHSEED` 0 and 123 give identical outputs, apart from the internal order of the base-GRN pickle's dicts and sets. |
| A6 | `normalizeImportanceScores` and `normalizeForModelPerformance` return new dicts. COP models chain the normalised scores into `delineateComplexScores` explicitly (same values as before). |
| A7 | Writes to `TF`, not `i`. |
| A8 | `act_act`/`actCOP_act` use `filter_int_TSS - blacklist`; the other models keep the plain TSS filter. |
| A9 | `normalizeForModelPerformance` uses its `score_type` argument, now defaulting to 2 (held-out MAE). Stage 3 stores the real standard deviations. The `1 - ratio/max_ratio` formula, which gives the worst model weight 0, is unchanged. |
| A11 | Replaced by an explicit `min_target_sum` setting, default `None` (no filter, which is what the pipeline effectively did). Setting 500 would skip 15 of the 100 expression targets in the test data. |
| A12 | Cross-modality modes use one expression/activity pair restricted to the shared cells and aligned row by row (asserted), built once. Same-modality modes use all cells of their modality, as the per-mode PBS scripts did. Before, `act_act` and `actCOP_act` ran on the shrunken shared-cell subset because the objects were overwritten in the loop. |
| A13 | Per target, a clique is used only if it does not contain the target and at least one member is a candidate regulator (`clique_member_rule='any'`; `'all'` is available). Candidate regulators not covered by a clique feature become single-TF features, so none is dropped. `makeCustomNetwork` also drops `TF == TG` edges. |
| A14 | The PCA integration logs PC1's explained variance and its correlation with the mean score. Below \|r\| 0.5 (`pca_min_abs_corr`) it warns and falls back to `meanrank`. On the test data both `PCA_1` (r = 0.02) and `PCA_2` (r = -0.08) fall back. |
| B1 | `baseGRN.py` creates `models/`. |
| B2 | `np.msort(x)` replaced by the identical `np.sort(x, axis=0)`. |
| B3 | An empty filtered network returns an empty network with a warning instead of an `IndexError`. |
| B4, B5, B7 | `verbose` uses the right variable; `cleanup()` uses no globals; a NaN TSS fails the distance filter. |
| C | The dip test gives bit-identical results, much faster: `np.unique` instead of `Counter`, and the hull and the 1,000 null-distribution dips per regulon are numba-compiled. On the test data binarisation takes 2 s of CPU (22 s with only the hull compiled). The AUC matrix goes to each worker once, and a progress bar shows. |
| D2 | One threshold file per network: `threshold_<network>.csv`. |
| D3 | `protein_coding_genes.txt` is rewritten only when its gene set changes. |
| D6 | `except Exception as e`, printing `repr(e)`. |
| F | `load_TF_list` uses its `path`. `rankIntegration` takes the top-n edges by score, ties broken by interaction name, instead of dropping every edge tied at the cut-off. |

Still open, because they need a decision rather than a code fix:

- **A9, second half:** the worst model of each mode still gets weight 0.
- **A10:** every network, including the gene-activity ones, is still scored on the expression matrix. The unused dense `ac_matrix` was removed; it would need to come back if activity networks are to be scored on activity.
- **A11:** whether to enable a minimum target signal, and at what value for log-normalised data.
- **A13:** `any` vs `all` clique members as candidates.
- **D1, D4, D5:** the output layout is unchanged, since other code (the benchmark) reads these paths.
- **B8, E (stage 1):** stage 1 was not changed.

Effect on the test dataset: the per-mode networks grow from 150-200 to 430-460 edges, mostly
through A3, and share 33-44% of their edges with the old ones. The networks of Thu's
7 Dec PBMC run were made with the old code.

**Speed-ups, without changing output.** Stages 2-4 on the test dataset with 4 cores went from
6m22s to 1m20s: stage 3 from 4m13s to 1m01s, stage 4 from 1m57s to 14s. Before and after each round
of speed-ups (but after the fixes), every output of stages 2-4 was saved, and the two sets were compared.
All were equal: pickles deep-compared, including dict and set order and float bits, and CSV and TSV
files byte for byte. Stage 3 scales with the number of cores, so the gain is larger on a full node.
[CHANGELOG.md](CHANGELOG.md) lists every change, with its reason and how it was checked.

- Stage 2/4: the `iterrows()` loops in `create_tfbs_re_map` and `create_re_tg_map` are column-wise (~25x faster).
- Stage 3: target genes are trained in a process pool with single-threaded XGBoost. XGBoost's CPU training gave
  bit-identical models for nthread = 1, 3 and all cores, over 362 models. Feature columns are read from a CSC
  matrix instead of an AnnData view per call, and clique sums are computed once per matrix.
- Stage 3: the training-set learning curve is computed only in the last cross-validation fold, the only one
  whose curves `xgb.train` keeps (~14% less training time). All modes and chunks go through the pool as one
  stream, so workers do not wait at each chunk's end.
- Stage 4: AUCell ranks the expression matrix once and compiles its numba kernel once, before forking. Before,
  each of the 4 workers recompiled it on every call, which took ~10x longer than the scoring. Unused inputs
  (eval and rank-deviation pickles, the dense activity matrix) are no longer loaded.
- Binarisation: see C above.

---

## A. Silently wrong results

These do not crash. They produce output that looks complete.

### A1. Stage 3 result dictionaries are shared across all 8 model modes

[modelling_v5.py:388-404](scripts/GRNforge/grn_prediction/modelling_v5.py#L388-L404) declares
`TG_models_exp_exp_scores`, `..._rank_deviation`, `..._evals`, `..._pred_performance`
**once, before** the `for model_mode in model_modes:` loop at
[line 409](scripts/GRNforge/grn_prediction/modelling_v5.py#L409). Every one of the eight modes
writes into those same four dicts (lines 488-491, 546-549, 602-605, 673-676), and they are
never cleared between modes.

The per-mode pickles written at
[lines 691-703](scripts/GRNforge/grn_prediction/modelling_v5.py#L691-L703) are therefore
cumulative: `model_expCOP_exp/` contains `exp_exp`'s results for every gene that `expCOP_exp`
skipped, and the last mode's pickle is a blend of all eight. Stage 4 loads these as eight
independent networks and rank-integrates them — so the integration is largely integrating
copies of the same contaminated dict.

The strongest evidence this is unintended: `TG_models_act_act_scores`,
`TG_models_exp_act_scores`, and `TG_models_act_exp_scores` are declared at lines 394-404 and
**never used anywhere**. The per-mode dicts were clearly the intent, and the refactor from
per-mode scripts (still visible in `.ipynb_checkpoints/`) into one loop dropped the reset.

**Fix:** move the four dict initialisations inside the `for model_mode` loop (or at minimum
re-assign `= {}` at the top of each mode iteration).

**Impact:** invalidates every per-mode network and every integrated network. This is the one
to fix first.

The same holds between chunks of one mode: each chunk's pickle also contains every earlier
chunk processed by the same process (observed, see G: chunk `1000_1999` holds 1,977 targets).
Within one mode that only wastes disk and time, because stage 4's merge overwrites the
duplicates with identical values. Running each mode as its own process, as Thu's PBMC run did,
avoids the cross-mode contamination.

### A2. Stage 3 mutates the shared `base_eGRN` in place

[modelling_v5.py:242-245](scripts/GRNforge/grn_prediction/modelling_v5.py#L242-L245):

```python
potential_regulators = base_eGRN.tg_tf_map[target[0]]
if target[0] in potential_regulators:
    potential_regulators.remove(target[0])
```

`potential_regulators` is a **reference** to the set stored in the base GRN, not a copy. The
`.remove()` permanently deletes that TF from `base_eGRN.tg_tf_map[gene]` for the remainder of
the process. Since all eight modes run in one process, mode 1 quietly edits the base network
used by modes 2-8, and self-regulating TFs are stripped from the candidate set globally.

The clique variant gets this right —
[line 276](scripts/GRNforge/grn_prediction/modelling_v5.py#L276) does
`set(base_eGRN.tg_tf_map[targets[0]])` and
[line 279](scripts/GRNforge/grn_prediction/modelling_v5.py#L279) uses `.discard()` — which
makes the non-clique version look like an oversight.

**Fix:** `potential_regulators = set(base_eGRN.tg_tf_map[target[0]])`.

### A3. `create_tf_re_map` keeps only the first motif's REs per TF

[baseGRN.py:167-178](scripts/GRNforge/grn_prediction/baseGRN.py#L167-L178):

```python
if TF not in self.tf_re_map:
    self.tf_re_map[TF] = self.tfbs_re_map[motif1]   # aliases the same set object
else:
    self.tf_re_map[TF].union(self.tfbs_re_map[motif1])   # returns a new set, discarded
```

Two defects in three lines:

1. `set.union()` **returns** a new set; it does not mutate. The return value is thrown away,
   so the `else` branch is a no-op. A TF that binds N distinct motifs ends up mapped to only
   the REs of whichever motif was encountered first.
2. The `if` branch assigns the *same set object*, so `tf_re_map[TF] is tfbs_re_map[motif1]`.
   Any later `.add()` on either one mutates both.

Identical pattern for `re_tf_map` at lines 175-178.

Because `create_tf_tg_map` is built on `tf_re_map`, this truncates the TF→TG candidate graph
that stage 3 uses to pick predictors for every single model. Of everything in this document
this is the finding most likely to change the biology of the output.

**Fix:** `self.tf_re_map[TF] = set(self.tfbs_re_map[motif1])` and
`self.tf_re_map[TF].update(self.tfbs_re_map[motif1])` (i.e. `|=`).

### A4. Chunk slicing drops one gene per chunk

[modelling_v5.py:412-415](scripts/GRNforge/grn_prediction/modelling_v5.py#L412-L415) computes
`chunk_end = i + step - 1`, then every mode slices
`var_names[chunk_start:chunk_end]` (e.g. [line 435](scripts/GRNforge/grn_prediction/modelling_v5.py#L435)).
Python slice ends are exclusive, so a chunk labelled `0-999` processes indices 0..998. The
final chunk clamps `chunk_end = n_gt - 1`, so the last gene in the dataset is never modelled
at all.

On the bundled test set (~100 overlapping genes) this is one chunk `[0:99]` → 99 genes, and
the file is still named `model_0_99_scores.pkl` as if it held 100.

**Fix:** slice `[chunk_start:chunk_end + 1]`.

### A5. Gene order depends on set iteration → runs are not reproducible

[modelling_v5.py:378-380](scripts/GRNforge/grn_prediction/modelling_v5.py#L378-L380):

```python
overlapping_genes = set(expression_adata.var_names).intersection(...)
expression_adata_i = expression_adata[:, list(overlapping_genes)].copy()
```

`list()` of a `set` of strings has an order that depends on Python's per-process string hash
seed, which is randomised by default. So:

- which genes land in which chunk changes between runs,
- which gene gets dropped by A4 changes between runs,
- and in `getTargetAndPredictorExpressionWithCliques`,
  [line 283](scripts/GRNforge/grn_prediction/modelling_v5.py#L283) derives `singlets` from a
  set difference, so the **column order of X** changes between runs. With
  `colsample_bytree: 0.8` and `colsample_bylevel`/`bynode` sampling, XGBoost sees different
  feature subsets and returns different importance scores for identical input.

**Fix:** sort — `sorted(overlapping_genes)`, `sorted(singlets)`. As a stopgap, export
`PYTHONHASHSEED=0` (the runner script does this).

### A6. Stage 4 normalisation functions mutate their inputs

[grn_postprocessing.py:250](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L250)
and [:267](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L267) both do
`new_scores = scores.copy()` — a **shallow** copy. The inner `{TF: score}` dicts are shared,
so `new_scores[TG][TF] = ...` writes straight through into the caller's
`TG_models_scores[model]`.

This interacts badly with
[lines 1037-1041](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L1037-L1041):

```python
new_scores = normalizeImportanceScores(TG_models_scores[model], top_k_threshold=k)
if "COP" in model:
    new_scores = delineateComplexScores(TG_models_scores[model])
```

For COP models the `normalizeImportanceScores` return value is **discarded** and
`delineateComplexScores` is handed `TG_models_scores[model]` — which happens to already be
normalised, but only via the aliasing bug. The code works by accident. Fix the shallow copy
without fixing this call and COP models silently switch to un-normalised scores.

**Fix:** `copy.deepcopy`, and chain explicitly:
`new_scores = delineateComplexScores(new_scores)`.

### A7. `delineateComplexScores` writes to a stale variable

[grn_postprocessing.py:717-722](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L717-L722):

```python
else:
    if TF not in new_scores[TG]:
        new_scores[TG][TF] = scores[TG][TF]
    else:
        if new_scores[TG][TF] < scores[TG][TF]:
            new_scores[TG][i] = scores[TG][TF]      # <-- `i`, not `TF`
```

`i` is the loop variable from the complex-splitting branch above. In the `else` branch it
holds whatever TF name was last processed as part of a complex — so the score is assigned to
an unrelated TF. The branch fires whenever a TF appears both inside a complex and as a
singleton, which is common.

**Fix:** `new_scores[TG][TF] = scores[TG][TF]`.

### A8. The blacklist leaks into every subsequent model

[grn_postprocessing.py:1046-1051](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L1046-L1051):

```python
if model == 'act_act' or model == 'actCOP_act':
    filter_int_TSS.difference_update(blacklist)
    regulons_all[model], ... = makeCustomNetwork(new_scores_all, ..., filter_interactions=filter_int_TSS, ...)
else:
    regulons_all[model], ... = makeCustomNetwork(new_scores_all, ..., filter_interactions=filter_int_TSS, ...)
```

`difference_update` mutates `filter_int_TSS` **in place**, and `filter_int_TSS` is
`all_interactions_to_keep[100000]` (line 1020). Once `act_act` has been processed, every model
processed after it in the loop is also blacklist-filtered. With
`models = ['exp_exp', 'act_act', ...]` that is six of the eight.

Note also that the two branches call `makeCustomNetwork` with **identical arguments** — the
`if` exists purely for its side effect, which is the bug.

**Fix:** `local_filter = filter_int_TSS - blacklist` and pass that.

### A9. Model-performance weighting uses training error

[grn_postprocessing.py:275-278](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L275-L278)
reads `performance[i][1]`. The tuple written by stage 3
([modelling_v5.py:491](scripts/GRNforge/grn_prediction/modelling_v5.py#L491)) is
`(data_mean, train_mae, test_mae, test_mae_std, train_mae_std)` — index 1 is **train** MAE.
Weighting a model's confidence by its training error rewards overfitting; index 2 is almost
certainly what was meant.

Two related problems in the same function:

- `error_mean_ratio[TG] = 1 - (ratio / max_ratio)` gives the single worst model a weight of
  exactly **0**, zeroing all of its importance scores, and lets one outlier set the scale for
  every other model.
- The tuple's std fields are fake. `trainModelCV` computes `std_test_mae`/`std_train_mae` at
  [lines 202-203](scripts/GRNforge/grn_prediction/modelling_v5.py#L202-L203) but then assigns
  the **means** to the std attributes at
  [lines 220-221](scripts/GRNforge/grn_prediction/modelling_v5.py#L220-L221):
  `self.test_mae_std = mean_test_mae`. Elements [3] and [4] are duplicates of [2] and [1].

### A10. AUCell always scores against the expression matrix

[grn_postprocessing.py:1100](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L1100)
calls `aucell(ex_matrix, signatures, ...)` for all 16 samples in `new_samples`, including
`act_act` and `actCOP_act`. `ac_matrix` is built at
[line 851](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L851) and never read.
Either the activity-derived regulons should be scored on activity, or `ac_matrix` is dead
code — worth a decision either way.

### A11. The `sum(y) < 500` count filter does nothing

Four sites — [476](scripts/GRNforge/grn_prediction/modelling_v5.py#L476),
[534](scripts/GRNforge/grn_prediction/modelling_v5.py#L534),
[590](scripts/GRNforge/grn_prediction/modelling_v5.py#L590),
[661](scripts/GRNforge/grn_prediction/modelling_v5.py#L661) — all read:

```python
if sum(y) < 500:
    print('skip',  target_gene, 'for number of counts')
```

There is no `continue`. The message prints and the gene is modelled anyway. (Compare the
predictor-count filter immediately below each one, which *does* `continue`.) Also `y` is
2-D `(n_cells, 1)` from `.toarray()`, so `sum(y)` is a length-1 array, not a scalar.

### A12. Cross-modality row alignment **[verify]**

[modelling_v5.py:422-425](scripts/GRNforge/grn_prediction/modelling_v5.py#L422-L425) subsets
cells to the intersection, but only for the four cross-modality modes, and it **reassigns**
`expression_adata_i` / `geneactivity_adata_i` inside the loop — so the objects shrink
cumulatively across chunks and modes rather than being re-derived.

More importantly, for `act_exp` the code takes `X` from `geneactivity_adata_i`
([line 520](scripts/GRNforge/grn_prediction/modelling_v5.py#L520)) and `y` from
`expression_adata_i` ([line 526](scripts/GRNforge/grn_prediction/modelling_v5.py#L526)),
then feeds them to XGBoost positionally. `.isin()` preserves each object's own row order. If
the two `.h5ad` files store cells in different orders, row *i* of X and row *i* of y are
**different cells** and the cross-modality models are fitting noise. Needs a runtime check:

```python
assert list(expression_adata_i.obs_names) == list(geneactivity_adata_i.obs_names)
```

### A13. COP modes put the target's own signal among its predictors **[observed]**

In `getTargetAndPredictorExpressionWithCliques`
([modelling_v5.py:276-301](scripts/GRNforge/grn_prediction/modelling_v5.py#L276-L301)), the
target is removed from `potential_regulators` (line 279), but `potential_regulators` is only
used to pick the singlets (line 283). The clique features are built from **every** clique in
`cliques` (lines 292-301). The list is neither limited to cliques among the target's candidate
regulators nor stripped of cliques that contain the target itself. Two consequences:

1. **Target leakage.** When the target is a TF that belongs to a clique, that clique's feature
   is a sum that includes the target's own column. In the same-modality modes (`expCOP_exp`,
   `actCOP_act`) that column *is* `y`, so XGBoost partly predicts `y` from itself.
   `delineateComplexScores` then passes the clique's score to every member, the target
   included. That is how TF→same-TF self-loops reach the final networks. The non-COP modes have
   none, because there the target is removed.
2. **The base GRN does not restrict clique predictors.** Every target gets the same clique
   features (median 70-135 per target in the PBMC run), whatever `tg_tf_map` says. Stage 4's
   TSS filter removes the implausible edges afterwards, but during training those features
   still compete for importance with the plausible ones. **[verify]** whether this was
   intended.

Observed in the stage-3 scores of the two complete COP modes of the 7 Dec 2026 PBMC run:

| mode | targets in a clique with themselves | that clique is the top feature | median importance share: own clique vs best other feature |
|---|---|---|---|
| `actCOP_act` | 382 of 12,550 | 266 (70%) | 0.27 vs 0.07 |
| `actCOP_exp` | 217 of 12,703 | 12 (6%) | 0.02 vs 0.08 |

The same-modality mode is strongly affected. In the cross-modality mode the target's own
accessibility predicts its expression only weakly. The final networks of that run have
28 / 35 / 5 / 7 self-loops in `expCOP_exp` / `actCOP_act` / `expCOP_act` / `actCOP_exp`, and
none in the four non-COP modes. The two most affected modes, `expCOP_exp` and `actCOP_act`,
feed both the `_1` and the `_2` integrated networks.

**Fix:** per target, keep only the cliques that do not contain the target and whose members are
candidate regulators. Whether *any* member or *all* members must be candidates is a design
choice. As a safety net, drop `TF == TG` edges in `makeCustomNetwork`.

### A14. PCA integration does not check that PC1 reflects the consensus **[observed]**

The `PCA` mode of `rankIntegration`
([grn_postprocessing.py:582-587](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L582-L587))
correlates PC1 with the mean score across modes and only uses that correlation to fix the sign.
It never checks how large the correlation is. In the 7 Dec 2026 PBMC run, the correlation was
0.87 for `PCA_1` but −0.09 for `PCA_2` (flipped to +0.09). So `PCA_2` ranks edges by a
component almost unrelated to the cross-mode consensus, and nothing warns about it.

**Fix:** log PC1's explained variance and the correlation. Warn, or fall back to `meanrank`,
below a threshold such as |r| < 0.5.

---

## B. Crash risks

### B1. `models/` does not exist

`baseGRN.py` writes `models/baseGRN_500k.pickle` at
[line 302](scripts/GRNforge/grn_prediction/baseGRN.py#L302) without creating the directory —
so stage 2 does all its work and then dies with `FileNotFoundError` on the final line.
`modelling_v5.py` creates its own output dirs
([line 685](scripts/GRNforge/grn_prediction/modelling_v5.py#L685)); `baseGRN.py` does not.
The runner script pre-creates it.

### B2. `np.msort` was removed in NumPy 2.0

`pySCENIC_binarization.py` uses it at
[line 80](scripts/GRNforge/grn_postprocessing/pySCENIC_binarization.py#L80) and
[line 180](scripts/GRNforge/grn_postprocessing/pySCENIC_binarization.py#L180). It was
deprecated in NumPy 1.24 and **deleted** in 2.0. `requirements.txt` does not pin `numpy` at
all, so a fresh `pip install` can resolve to 2.x and stage 4 dies with `AttributeError` at
the binarization step. Pin `numpy<2` (the pinned `pandas==2.0.3` / `scipy==1.11.1` are from
that era anyway).

### B2b. `pybedtools==0.9.1` cannot build on a modern `setuptools` **[confirmed]**

`requirements.txt` pins `pybedtools==0.9.1`, whose `setup.py` does `import pkg_resources`
before falling back to `sys.exit("...setuptools was not found")` on `ImportError`. Recent
`setuptools` (>=81, current as of this writing: 84.x) dropped `pkg_resources` entirely as
part of deprecating `easy_install` — so a completely fresh `pip install setuptools` still
trips this, and the resulting error message ("setuptools was not found") is misleading since
setuptools *is* installed, just without the submodule this old build script needs.
`--no-build-isolation` does not help either — pip's build isolation was never the problem,
the interpreter running `setup.py` genuinely lacks `pkg_resources`.

**Fix:** pin `setuptools<81` before installing `pybedtools` (verified: restores
`import pkg_resources`). The runner script does this. A real fix upstream would be
upgrading to a newer `pybedtools` release that doesn't touch `pkg_resources`, but that's a
`requirements.txt` version bump outside the scope of a drive-by patch.

### B2c. `xgboost==2.1.3`'s Linux wheel pulls multi-GB CUDA libraries **[confirmed]**

Its wheel metadata declares `nvidia-nccl-cu12` (342 MB alone) as a hard dependency on Linux
x86_64, regardless of whether GPU support is ever used — and the pipeline never uses it: the
`params` dict at
[modelling_v5.py:362](scripts/GRNforge/grn_prediction/modelling_v5.py#L362) sets
`"device": "cpu"` explicitly. On a network with restricted or throttled egress (observed on
an HPC compute node here — repeated `Download failed... not enough bytes received` on this
one file), this alone can stall a `pip install -r requirements.txt` indefinitely.

**Fix:** `pip install --no-deps xgboost==2.1.3`, then let `requirements.txt` supply its real
runtime dependencies (`numpy`, `scipy`). Verified CPU `DMatrix` training works with
`nvidia-nccl-cu12` absent; `pip check` reports the missing declared dependency but it's
cosmetic. The runner script does this before processing `requirements.txt` — and the
`xgboost==2.1.3` line has to be excluded from that later `pip install -r requirements.txt`
too, since pip's resolver re-examines every line in the file even for already-satisfied
requirements, and re-pulls `nvidia-nccl-cu12` as a dependency of it on the second pass.

### B2d. `/tmp` can be a small, separate, near-full filesystem **[confirmed, environment-specific]**

On the HPC node this was tested on, `/tmp` is its own ~16G root-filesystem mount, already at
96% (786M free), while `/home` (where the repo and conda envs live) had 21G free. `pip`,
`conda`, and Python's `tempfile` all default to staging downloads and package builds in
`TMPDIR`/`/tmp`, so a routine `pip install -r requirements.txt` failed with
`OSError: [Errno 28] No space left on device` mid-download — a large package (see B2c) just
made it visible first; smaller installs would eventually have hit the same ceiling. This is a
property of the specific machine, not the repo, but it's the kind of thing that silently
kills an unattended overnight run with no clue in the pipeline's own logs.

**Fix:** point `TMPDIR` at a directory on the same filesystem as the repo before running
`conda`/`pip` at all. The runner script sets `TMPDIR="$REPO_ROOT/.tmp"`.

### B3. Empty-network `IndexError` in both network builders

`makeCustomNetwork`
([line 392-395](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L392-L395)):

```python
number_edges = min(number_edges, len(inital_interactions))
thres = inital_interactions[number_edges - 1][2]
```

If the interaction filter removes everything, `number_edges` becomes `0` and the index is
`[-1]` on an empty list → `IndexError`. `rankIntegration` has the identical pattern at
[line 604-607](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L604-L607) with
`sorted([])[-1]`.

This is a realistic failure on the small test dataset, and `supportrank` makes it likelier:
it only emits an interaction when ≥2 networks contain it
([line 558-565](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L558-L565)), so it
can legitimately return an empty dict.

### B4. `rankIntegration(verbose=True)` raises `NameError`

[line 600-601](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L600-L601):

```python
if verbose:
    print(f"Total initial interactions: {len(inital_interactions)}")
```

`inital_interactions` does not exist in this function — it was copy-pasted from
`makeCustomNetwork`. Dormant only because `__main__` passes `verbose=False`. Turning on
verbosity to debug something else will crash the run.

### B5. `ModelGRN.cleanup()` raises `NameError`

[modelling_v5.py:102-121](scripts/GRNforge/grn_prediction/modelling_v5.py#L102-L121)
references bare `params`, `X`, `y`, `feature_map` — module-level names that do not exist at
class scope. Never called from `__main__`, so dormant, but it is a trap for anyone trying to
reduce the pickle sizes.

### B6. `getTargetAndPredictorExpression` reads a global instead of its argument

[modelling_v5.py:240-245](scripts/GRNforge/grn_prediction/modelling_v5.py#L240-L245) — the
parameter is `targets`, the body uses `target[0]`. It only works because `__main__` assigns a
module-level `target = [target_gene]` immediately before each call. Calling this function from
a notebook, or reordering the `__main__` block, silently uses a stale gene. The clique variant
correctly uses `targets`.

### B7. `create_re_tg_map` can build a length-mismatched filter **[verify]**

[baseGRN.py:197-211](scripts/GRNforge/grn_prediction/baseGRN.py#L197-L211) appends to
`pass_filter` inside `if center <= k:` / `if center > k:`. If `k` (the TSS) is `NaN` both
comparisons are `False`, nothing is appended, and the subsequent
`Filtered_TG_peak_data['pass_filter'] = pass_filter` raises `ValueError: Length mismatch`.
Stage 1 coerces TSS with `errors='coerce'` and skips NaN rows when writing `tss.bed`, so this
should not fire on the bundled data — but it is one `else:` away from being safe.

### B8. Stage 1 external dependencies

- Needs the annotation **uncompressed**:
  [filter_peak_and_find_motifs.py:23](scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py#L23)
  opens `gencode.v38.annotation.gff3`, while the README's `wget` fetches `.gff3.gz`. Must
  `gunzip`.
- `pybedtools` requires the **`bedtools` binary** on `PATH`. It is not in `requirements.txt`
  and not mentioned in the README. `conda install -c bioconda bedtools`.
- [lines 127-134](scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py#L127-L134)
  query Ensembl over the network via `pybiomart`, with no retry and no cache. An unattended
  overnight run dies here if biomart is slow or down. Worth caching
  `TSS_annotation_HG38.csv` and short-circuiting if it exists.
- **[confirmed, hit during testing]** `Server(host='http://www.ensembl.org')`
  ([line 127](scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py#L127)) 404s as of
  this writing — Ensembl restructured their main site and now serves an "Ensembl URL
  Resolver" redirect page instead of the biomart registry at that host, breaking
  `pybiomart`'s `server.marts[...]` call outright (`requests.exceptions.HTTPError: 404`).
  The resolver page points at a dated archive mirror
  (`jun2026.archive.ensembl.org/biomart/martservice?type=registry`, confirmed to return 200
  with the actual registry over both HTTP and HTTPS).

  Using `https://` there hits a **second, independent bug in `pybiomart==0.2.0` itself**:
  `Base._add_http_prefix`
  (`pybiomart/base.py`, installed at
  `.../site-packages/pybiomart/base.py`) reads
  `if not url.startswith('http://') or url.startswith('https://'): url = 'http://' + url`.
  For any `https://` URL, `not url.startswith('http://')` is already `True` (the strings
  differ at the 5th character), so the condition is `True` regardless of the second clause —
  the intended `not (startswith('http://') or startswith('https://'))` got parenthesized
  wrong. Every `https://` host gets `http://` prepended in front of it, producing
  `http://https://jun2026.archive.ensembl.org`, which downstream code mangles into a request
  to host `'https'` port `80` (`NameResolutionError: Failed to resolve 'https'`) — this is
  what a naive `https://` fix produces.

  Two more problems surfaced chasing this, both now worked around in
  [filter_peak_and_find_motifs.py](scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py):

  1. **`Mart`/`Dataset` re-derive their own host from the registry XML, ignoring the
     `Server`'s host.** `Server._fetch_marts` → `_mart_from_xml`
     (`pybiomart/server.py`) builds each `Mart` from the `host` attribute in the
     registry XML response itself, and `Mart._dataset_from_xml` (`pybiomart/mart.py`)
     does the same for `Dataset`. The archive's registry XML advertises its *own*
     internal host, which is not necessarily reachable — so even with a correct
     `Server(host=...)`, subsequent `.datasets[...]`/`.query(...)` calls could silently
     go to a different, unreachable host. Worked around by force-setting
     `mart._host = server.host` immediately after fetching the mart (no public setter
     exists — `host` is a read-only property backed by `_host`).
  2. **`jun2026.archive.ensembl.org` itself proved unreliable** — its registry endpoint
     (`type=registry`) answered fine, but its configuration endpoint
     (`type=configuration`, needed to actually run a query) returned a
     "Service unavailable... temporarily unavailable" HTML page (with an HTTP 200
     status, so it doesn't even fail loudly) or hung outright on retry. Switched to the
     live `asia.ensembl.org` mirror instead, which Ensembl's own outage page links as a
     working alternative to the (apparently degraded) main site — confirmed to return
     real TSS data for `hsapiens_gene_ensembl` end-to-end.
  3. **Ensembl's WAF rejects the default `python-requests` User-Agent** with `403
     Forbidden`, while curl's default UA and any browser-like UA are accepted.
     `pybiomart`'s `ServerBase.get` calls `requests.get(self.url, params=params)`
     directly with no way to pass custom headers, so there's no way to fix this by
     configuring `pybiomart` — the script monkeypatches `requests.get` at import time
     to inject a `User-Agent` header on every call.

  **Net result:** `Server(host='http://asia.ensembl.org')`, the `mart._host` override,
  and the `requests.get` User-Agent patch, together, are what it actually takes to make
  this block run today. Every part of this is inherently fragile — it depends on
  Ensembl's current site structure, which mirror happens to be up, and which UA their
  WAF happens to allow — and none of it is under this repo's control. The durable fix is
  to vendor/cache `TSS_annotation_HG38.csv` once (see the point above) so routine runs
  never touch Ensembl's website at all, and only regenerate it deliberately when the
  annotation needs updating.

---

## C. The line 1107 stall (from the earlier investigation)

`thresholds = binarize(aucs_mtx.T.values, seed=43, num_workers=3, method="hdt")`
([line 1107](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L1107)) is slow for
three compounding reasons, and reports no progress, so it is indistinguishable from a hang:

1. **The dip test is not vectorised.** `diptst`
   ([pySCENIC_binarization.py:51-67](scripts/GRNforge/grn_postprocessing/pySCENIC_binarization.py#L51-L67))
   draws `numt=1000` null samples per regulon and runs `dip_fn` on each via
   `np.apply_along_axis` — a Python loop over 1000 invocations of a pure-Python GCM/LCM
   `while` loop. Cost is O(1000 × n_cells) of interpreted Python **per regulon**, repeated for
   each of the 16 entries in `new_samples`.
2. **The whole AUC matrix is pickled into every task.**
   [pySCENIC_binarization.py:227-229](scripts/GRNforge/grn_postprocessing/pySCENIC_binarization.py#L227-L229)
   builds `[(auc_mtx, c, seed, method) for c in range(auc_mtx.shape[0])]` — `auc_mtx` is the
   full array, serialised and piped once **per regulon** instead of once per worker.
3. **`tqdm` is imported and never used**
   ([pySCENIC_binarization.py:150](scripts/GRNforge/grn_postprocessing/pySCENIC_binarization.py#L150)),
   so there is no progress signal at all.

There is also a genuine deadlock possibility: `multiprocessing.Pool` forks by default on
Linux, and by this point NumPy/SciPy/scikit-learn/pandas have all been active. A worker that
inherits a locked BLAS mutex hangs forever, which looks identical from outside.

**To tell them apart:** `ps -eLf | grep python` — three workers pegged near 100% CPU means
merely slow; three idle workers means a fork deadlock. Mitigations: `method="bic"` (much
faster), a smaller `numt`, `multiprocessing.set_start_method("spawn")`, or
`OMP_NUM_THREADS=1` / `OPENBLAS_NUM_THREADS=1` (the runner script sets these).

---

## D. Output layout and hygiene

### D1. Per-model networks are written outside the run folder

[line 1059](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L1059) sets
`path_to_save_models = result_folder_1`, i.e. plain `'results/'`. The 32 pickles written at
lines 1061-1068 land in the results root with `run_name` nowhere in the filename — only
`n_edges`. Two runs with the same `n_edges` overwrite each other silently. Same problem for
`all_interactions_to_keep_per_TSS_thresold.pkl`
([line 924](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L924); also note the
`thresold` typo, which is now load-bearing since line 927 reads it back).

### D2. The threshold CSV is overwritten 16 times

`path_to_thresholds` is a single fixed path
([line 834](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L834)) written inside
the `for sample in new_samples:` loop
([line 1108](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L1108)). Only the last
sample's thresholds survive; the other 15 are lost. The binary matrices written at line 1114
*are* per-sample, so this is inconsistent as well as lossy.

### D3. Postprocessing overwrites a tracked input file

[lines 857-860](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L857-L860) rewrite
`data/universal_files/protein_coding_genes.txt` — a checked-in input — as a side effect of
running the pipeline. Iterating a `set`, so the line order churns on every run and dirties
the working tree.

### D4. Absolute and relative paths are mixed in one script

[line 943](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L943) builds
`folder_path = gparent_dir + '/' + base_result_path + ...` (absolute, derived from
`__file__`), while every other path in the same `__main__` is cwd-relative. It happens to work
when cwd is the repo root, which is also what the relative paths require — but the two would
diverge for anyone running from elsewhere, in opposite directions.

### D5. `run_name` differs between stages

Stage 3 uses `run_name = 'run_1/'` (trailing slash,
[modelling_v5.py:344](scripts/GRNforge/grn_prediction/modelling_v5.py#L344)); stage 4 uses
`run_name = 'run_1'`
([grn_postprocessing.py:826](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L826)).
The doubled slashes are harmless on POSIX but the two constants must be edited in sync, and
nothing enforces that.

### D6. Bare `except:` on all 12 data-extraction calls

Every `getTargetAndPredictorExpression*` call in stage 3 is wrapped in
`try: ... except: print('warning: ', target_gene, 'not found'); continue`. A bare `except`
catches `KeyboardInterrupt` and `MemoryError` as well as genuine shape/index bugs, and reports
all of them as "not found". Combined with **A1**, a mode in which *every* gene raises still
writes a full-looking pickle — containing the previous mode's results. At minimum use
`except Exception as e:` and print `repr(e)`.

---

## E. Performance (relevant at genome scale, not on the test set)

- `create_tfbs_re_map`
  ([baseGRN.py:137](scripts/GRNforge/grn_prediction/baseGRN.py#L137)) and `create_re_tg_map`
  ([line 218](scripts/GRNforge/grn_prediction/baseGRN.py#L218)) iterate with
  `df.iterrows()` over the full motif-hit table — the dominant cost of stage 2, and the reason
  stage 4 re-runs it seven times (once per TSS threshold) rather than filtering once.
- `makePandasNetwork`
  ([line 294](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L294)) materialises a
  dense `n_TF × n_TG` frame per network, for all 16 networks.
- Stage 1's `bedfile1.intersect(bedfile2, ...)`
  ([filter_peak_and_find_motifs.py:211](scripts/GRNforge/tfbs_detection/filter_peak_and_find_motifs.py#L211))
  runs without `-sorted`, so bedtools holds the full interval set in memory. The 2.5 Mb TSS
  windows make those intervals large.

---

## F. Smaller things

- `load_TF_list` ignores its `path` argument and reads the module-global `Lovering_TF_list`
  ([baseGRN.py:62](scripts/GRNforge/grn_prediction/baseGRN.py#L62)). Works only from
  `__main__`, where that global happens to be defined.
- `rankIntegration` selects with `if score > thres` (strict) and the tie-breaking clause is
  commented out
  ([line 620](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L620)). Rank-based
  integration produces heavy integer ties, so the returned network is routinely smaller than
  the requested `interactions=20000` — and empty if everything ties at the threshold. It also
  iterates `integrated_interactions` in dict order rather than sorted order.
- `rank_dict_values` sorts ascending, so the *highest* value gets the *highest* rank number,
  but the comment at
  [line 511](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L511) says "lowest rank
  = highest value". The code is self-consistent; the comment is not.
- `bed_file_bl[9]` is computed at
  [line 839](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L839) and never used.
- `makePandasNetwork` derives target genes via `x.split('~')[1]`
  ([line 302](scripts/GRNforge/grn_postprocessing/grn_postprocessing.py#L302)). Correct only
  because complexes are delineated first — any complex key `TF1~TF2~TG` reaching this function
  yields `TF2` as the "target gene".
- `.ipynb_checkpoints/` directories are committed to the repo.

---

## G. Checked against real output (2026-12-09)

Source: Thu's full-PBMC run. She ran stage 4 on 7 Dec 2026, on her own machine, with her own
copy of the code (version unknown; the log is `grn_postprocessing_optimized_run.log`). The
outputs are on the VSC under `26BVM-Thu_GRNforge/results/PBMC/GRNforge/new/`, mirrored
(git-ignored) at `results/PBMC/GRNforge/new/`; `results/PBMC/GRNforge/README.md` describes
them. Stage 4 is complete. Stage 3 is complete only for `actCOP_act` and `actCOP_exp`.

| item | in that output? | evidence |
|---|---|---|
| A1, across modes | not seen | Target counts are not cumulative: `actCOP_exp`, which runs first, has 12,703 targets; `actCOP_act` has 12,550. The modes share few edges (Jaccard 0.03-0.16). They evidently ran as separate processes |
| A1, across chunks | yes | Each chunk pickle holds every earlier chunk (chunk `1000_1999`: 1,977 targets). Harmless after the merge |
| A4 | not checkable | Chunks hold fewer than 1,000 targets anyway, because the predictor-count filter skips genes |
| A8 | consistent | `exp_exp`, processed before `act_act`, has 6 blacklisted edges; every later mode has 0 |
| A13 | yes | See A13 |
| A14 | yes | `PCA_2`: r = −0.09 |
| D2 | yes | `threshold.csv` holds only `PCA_2`'s 219 regulons |
| F, `rankIntegration` ties | yes | `supportrank_2` has 19,459 edges instead of 20,000 |

---

## Suggested order of work

1. **A1** (reset the stage-3 dicts) — nothing downstream is meaningful until this is fixed.
2. **A3** (`create_tf_re_map` union) — rebuilds the base GRN, so it invalidates stages 3-4.
3. **A2**, **A4**, **A5**, **A13** — cheap, and they change which genes/predictors are modelled.
4. Re-run the pipeline end to end, then revisit **A6-A9** with real output to compare against.
5. **B1**, **B2**, **B8** are environment/plumbing and are handled by
   `run_pipeline_overnight.sh`.
