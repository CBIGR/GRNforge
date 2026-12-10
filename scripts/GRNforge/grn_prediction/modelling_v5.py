# This script contains first a copy of the ModelGRN class to train an XGBoost model.
# It also depends on a pre-calutaed eGRN object, that is usually prepared by the baseGRN script adn imported as pickle
# The script wil then calcuate for a provided model mode (e.g. exp_exp) and a range of target genes k-times an XG-boost model to predict TG 
# expression from all potentia TFs. After models are calcauted, the importance scores across repretitions are averaged and normalized within each model 
# by the total sum across all regulators. 

### import all dependencies
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np
from sklearn.model_selection import KFold
from collections import defaultdict
from sklearn.model_selection import train_test_split
from datetime import datetime
import os
import sys
import pandas as pd
import anndata as ad
import sklearn.metrics
import pickle
import gzip
import io
import contextlib
import multiprocessing
import scipy.sparse as sp
from baseGRN import EnhancerGRN  # not called here, but needed to unpickle the base GRN (saved as __main__.EnhancerGRN)

class ModelGRN:
    """
    This class should be able to run the modelling for each GRN. It should save all model relevenat information
    for further look-up, and be able to perform all necessary functionalities for the GRN model. Ideally, models
    will be named according to their respective targets.
    """
    def __init__(self, X, y, feature_map, params=None):
        # pandas dataframe for the full data
        self.params                = params    # Dictionalry to pass to XGboost
        self.X                     = X
        self.y                     = y
        self.feature_map           = feature_map
        self.X_train               = None
        self.X_test                = None
        self.y_train               = None
        self.y_test                = None
        self.y_pred                = None
        self.y_pred_train          = None
        self.model                 = None
        self.random_seed           = None
        self.num_training_rounds   = 300
        self.early_stopping_rounds = 20
        self.importance_scores     = None
        self.importance_scores_stdrnk = None
        self.evals_result          = {}
        self.test_mae              = None
        self.train_mae             = None
        self.test_mae_std          = None
        self.train_mae_std         = None
        self.data_mean             = None

    def makeTrainTestSplit(self, test_size=0.2):
        """
        Make a train and test split with the corresponding sklearn function
        """
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        # Train model

    def trainModel(self, importance_type="gain"):
        """
        Function trains the XGBoost model and applies it consecutively to the train and test set. 
        All values are saved in the model class.
        """

        # DMatrix for XGBoost (optional, but efficient)
        dtrain = xgb.DMatrix(self.X_train, label=self.y_train)
        dtest  = xgb.DMatrix(self.X_test, label=self.y_test)
        print(dtrain)
        num_round = self.num_training_rounds
        watchlist = [(dtrain, "train"), (dtest, "eval")]
        #print(params)
        self.model = xgb.train(self.params, dtrain, num_round, evals=watchlist,  early_stopping_rounds=20, evals_result=self.evals_result, verbose_eval=False)
        
        # Predictions
        self.y_pred_test  = self.model.predict(dtest)
        self.y_pred_train = self.model.predict(dtrain)
        mse_train = mean_squared_error(self.y_train, self.y_pred_train)
        mse_test  = mean_squared_error(self.y_test, self.y_pred_test)
        mae_train = mean_absolute_error(self.y_train, self.y_pred_train)
        mae_test  = mean_absolute_error(self.y_test, self.y_pred_test)
        print(f"Mean Squared Error train: {mse_train}")
        print(f"Mean Squared Error test: {mse_test}")
        print(f"Mean: {np.mean(self.y)}")
        print(f"Rooe mean Squared Error: {mse_test**0.5}")

        # get importance scores
        self.importance_scores        = self.model.get_score(importance_type=importance_type)  # Default is 'weight'
        self.mapped_importance_scores = {self.feature_map.get(key, key): value for key, value in self.importance_scores.items() }
        self.test_mae                 = mae_test
        self.train_mae                = mae_train
        self.data_mean                = np.mean(self.y)
    
    def cleanup(self):
        """
        Since for now I want to have access to all models via pickle, it demands way too much space on the disk.
        Lets see how much remains when we clean up everything but the model itself... this is sufficently small.
        """
        self.X                     = None
        self.y                     = None
        self.X_train               = None
        self.X_test                = None
        self.y_train               = None
        self.y_test                = None
        self.y_pred                = None
        self.y_pred_train          = None
        self.random_seed           = None
        self.num_training_rounds   = 300
        self.early_stopping_rounds = 20
        #self.importance_scores     = None
        self.evals_result          = {}
        
    def trainModelCV(self, importance_type="gain", n_splits=10):
        """
        Train and evaluate the model using k-fold cross-validation, integrating feature importance scores across folds.
        This model will make k models on slighly different splits of the data. The variance in importance score ranking 
        is first reported, before the new model score is set to an average across all folds to add stability.
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
        # Initialize lists to store metrics
        train_mse_list = []
        test_mse_list = []
        train_mae_list = []
        test_mae_list = []
        
        # Initialize a defaultdict to accumulate importance scores
        importance_accumulator = defaultdict(float)
        importance_ranks = defaultdict(list)
        
        # Loop over the folds
        folds = list(kf.split(self.X_train))
        for fold, (train_index, test_index) in enumerate(folds):
            X_train_fold, X_test_fold = self.X_train[train_index], self.X_train[test_index]
            y_train_fold, y_test_fold = self.y_train[train_index], self.y_train[test_index]

            # Create DMatrix for this fold
            dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
            dtest = xgb.DMatrix(X_test_fold, label=y_test_fold)

            num_round = self.num_training_rounds
            # xgb.train copies each fold's learning curves into evals_result (dict.update), so only the last fold's
            # are kept. The training-set curve of the other folds was computed every round and then overwritten,
            # so it is only computed in the last fold. The models do not change: early stopping watches the last
            # set in the list, "eval", in every fold.
            last_fold = fold == len(folds) - 1
            watchlist = [(dtrain, "train"), (dtest, "eval")] if last_fold else [(dtest, "eval")]

            # Train the model
            model = xgb.train(self.params, dtrain, num_round, evals=watchlist, early_stopping_rounds=20, evals_result=self.evals_result if last_fold else {}, verbose_eval=False)
            
            # Predictions
            y_pred_train = model.predict(dtrain)
            y_pred_test = model.predict(dtest)
    
            # Compute metrics
            mse_train = mean_squared_error(y_train_fold, y_pred_train)
            mse_test = mean_squared_error(y_test_fold, y_pred_test)
            mae_train = mean_absolute_error(y_train_fold, y_pred_train)
            mae_test = mean_absolute_error(y_test_fold, y_pred_test)
    
            # Append to lists
            train_mse_list.append(mse_train)
            test_mse_list.append(mse_test)
            train_mae_list.append(mae_train)
            test_mae_list.append(mae_test)
            
            # Accumulate importance scores for this fold
            fold_importance_scores = model.get_score(importance_type=importance_type)
            sorted_features = sorted(fold_importance_scores.items(), key=lambda x: x[1], reverse=True)
            
#             for feature, score in fold_importance_scores.items():
#                 importance_accumulator[feature] += score
                
            for rank, (feature, score) in enumerate(sorted_features):
                importance_accumulator[feature] += score
                importance_ranks[feature].append(rank)
        
        # Average the importance scores across all folds
        num_folds = len(folds)
        averaged_importance_scores = {feature: score / num_folds for feature, score in importance_accumulator.items()}

        # Calculate the average pairwise rank deviation per feature
        rank_deviation = {}
        for feature, ranks in importance_ranks.items():
            pairwise_diffs = [abs(ranks[i] - ranks[i - 1]) for i in range(1, len(ranks))]
            rank_deviation[feature] = np.mean(pairwise_diffs) if pairwise_diffs else 0


        # Calculate mean and std of metrics across all folds
        mean_train_mse = np.mean(train_mse_list)
        std_train_mse = np.std(train_mse_list)
        mean_test_mse = np.mean(test_mse_list)
        std_test_mse = np.std(test_mse_list)
        mean_train_mae = np.mean(train_mae_list)
        std_train_mae = np.std(train_mae_list)
        mean_test_mae = np.mean(test_mae_list)
        std_test_mae = np.std(test_mae_list)
    
        # Print the results
        print(f"Mean Train MSE: {mean_train_mse} ± {std_train_mse}")
        print(f"Mean Test MSE: {mean_test_mse} ± {std_test_mse}")
        print(f"Mean Train MAE: {mean_train_mae} ± {std_train_mae}")
        print(f"Mean Test MAE: {mean_test_mae} ± {std_test_mae}")
        print(f"Mean: {np.mean(self.y)}")
        
        # After training, map the averaged importance scores
        #self.importance_scores        = self.model.get_score(importance_type=importance_type)  # Default is 'weight'
        self.mapped_importance_scores = {self.feature_map.get(key, key): value for key, value in averaged_importance_scores.items()}
        self.importance_scores_stdrnk = {self.feature_map.get(key, key): value for key, value in rank_deviation.items()}#rank_deviation
        
        # Store final metrics
        self.test_mae = mean_test_mae
        self.train_mae = mean_train_mae
        self.test_mae_std = std_test_mae
        self.train_mae_std = std_train_mae
        
        self.data_mean = np.mean(self.y)

class FeatureMatrix:
    """
    Gene-by-name column access to an AnnData matrix. columns(idx) returns the same array as
    adata[:, idx].X.toarray(), without building an AnnData view on every call, and the per-gene
    "has any signal" flags and complex (clique) sums are cached, because they are the same for every target.
    With to_csc=True a sparse matrix is converted to CSC once, which makes column slicing fast.
    """
    def __init__(self, adata, to_csc=False):
        X = adata.X
        # toarray() returns C order for CSR and Fortran order for CSC; keep the layout of the original matrix
        self._order = ('F' if X.format == 'csc' else 'C') if sp.issparse(X) else None
        if to_csc and sp.issparse(X) and X.format != 'csc':
            X = X.tocsc()
        self.X         = X
        self.var_names = adata.var.index
        self.col       = {name: i for i, name in enumerate(self.var_names)}
        self.n_obs     = adata.n_obs
        self._has_signal = {}
        self._cliques    = {}

    def columns(self, idx):
        sub = self.X[:, idx]
        return sub.toarray(order=self._order) if sp.issparse(sub) else np.array(sub)

    def isin(self, names):
        """Column positions of the genes in `names`, in matrix order (as adata.var.index.isin(names))."""
        return np.flatnonzero(self.var_names.isin(names))

    def has_signal(self, gene):
        if gene not in self._has_signal:
            self._has_signal[gene] = bool(np.any(self.columns([self.col[gene]])))
        return self._has_signal[gene]

    def clique_sum(self, members):
        """Summed signal of the (sorted) clique members, or None if all of them are zero everywhere."""
        if members not in self._cliques:
            clique_matrix = self.columns([self.col[tf] for tf in members])
            # Sum only if at least one gene in the clique has nonzero expression
            self._cliques[members] = clique_matrix.sum(axis=1) if np.any(clique_matrix) else None  # Sum across rows (cells)
        return self._cliques[members]


def _as_feature_matrix(adata):
    return adata if isinstance(adata, FeatureMatrix) else FeatureMatrix(adata)


def getTarget(adata, targets):
    """Target matrix (n_cells x 1) for `targets`, as adata[:, adata.var.index.isin(targets)].X.toarray()."""
    fm = _as_feature_matrix(adata)
    return fm.columns(fm.isin(targets))


def getTargetAndPredictorExpression(adata, base_eGRN, targets, random_state=42, verbose=True):
    """
    Extract the corresponding features from an adata and returns a matrix.
    Right now, the target should only be one gene, and predictors can be multiple genes.
    This step adds extra computational demands, but it is recomended to do this only for potential TFs to 
    keep the regression as clean as possible. Doing it e.g. like SCENIC causes problems when a TF is predictive (e..g when TF1 regulates TF2 but
    not vice versa, they are both predictive for each other, but TF2-TF1 regression would take away importance score from a true predictor, therefore
    weakening the power when looking at regulatory interactions only. 
    adata can be an AnnData object or a FeatureMatrix.
    """
    fm = _as_feature_matrix(adata)
    # prepare target gene
    print(fm.n_obs)
    y = fm.columns(fm.isin(targets))

    if verbose == True:
        print('potential regulators:', len(base_eGRN.tg_tf_map[targets[0]]))

    # copy, so removing the target does not edit the base GRN shared by all modes
    potential_regulators = set(base_eGRN.tg_tf_map[targets[0]])
    # remove target if necessary
    potential_regulators.discard(targets[0])

    idx = fm.isin(potential_regulators)
    X   = fm.columns(idx)

    if verbose == True:
        print('expressed regulators:', len(X[0]))
    feature_map = {f"f{i}": name for i, name in enumerate(fm.var_names[idx])}
    return y, X, feature_map



def getTargetAndPredictorExpressionWithCliques(adata, base_eGRN, targets, cliques, random_state=42, maxCliqueSize=20, clique_member_rule='any', verbose=True):
    """
    Extract the corresponding features from an adata and return a matrix.
    The target should only be one gene, and predictors can be multiple genes, including cliques.
    The clique in this case is a TF-complex, and this function creates the corresponding unified expression vectors acorss all clique members.

    Per target, a complex is only used if it does not contain the target itself (otherwise the target's
    own signal is among its predictors) and if its members are candidate regulators of the target in the
    base GRN: clique_member_rule='any' keeps a complex when at least one member is a candidate, 'all' only
    when every member is. Candidate regulators that are not part of any complex feature built for this
    target are used as single-TF features, so no candidate regulator is silently dropped.
    adata can be an AnnData object or a FeatureMatrix (which caches the complex sums across targets).
    """
    fm = _as_feature_matrix(adata)

    # control for too large cliques
    if maxCliqueSize != None:
        cliques = [clique for clique in cliques if len(clique) <= maxCliqueSize]
        
    # Prepare target gene
    print(fm.n_obs)
    y = fm.columns(fm.isin(targets))

    if verbose:
        print('potential regulators:', len(base_eGRN.tg_tf_map[targets[0]]))

    potential_regulators = set(base_eGRN.tg_tf_map[targets[0]])
    
    # Remove target if necessary
    potential_regulators.discard(targets[0])

    # Keep only complexes without the target whose members are candidate regulators of the target
    if clique_member_rule not in ('any', 'all'):
        raise ValueError("clique_member_rule must be 'any' or 'all'")
    member_test = any if clique_member_rule == 'any' else all
    cliques = [clique for clique in cliques
               if targets[0] not in clique and member_test(tf in potential_regulators for tf in clique)]

    # Compute clique-based features
    clique_names = []
    clique_vectors = []
    tf_in_clique = set()  # TFs represented by at least one complex feature

    for clique in cliques:
        clique = tuple(sorted(tf for tf in clique if tf in fm.col))  # Ignore TFs not in adata; sorted for a fixed column order
        if len(clique) > 1:  # Only consider valid cliques
            clique_vector = fm.clique_sum(clique)
            if clique_vector is not None:
                clique_name = "~".join(clique)  # Sorted to ensure consistency
                clique_names.append(clique_name)
                clique_vectors.append(clique_vector)
                tf_in_clique.update(clique)

    # Candidate regulators not represented by a complex feature, sorted so the feature order is reproducible
    singlets = sorted(potential_regulators - tf_in_clique)

    # Keep only singlets that are in adata and have nonzero expression
    singlets = [tf for tf in singlets if tf in fm.col and fm.has_signal(tf)]

    # Retrieve expression for singlet regulators
    if singlets:
        X_singlets = fm.columns([fm.col[tf] for tf in singlets])
    else:
        X_singlets = np.empty((fm.n_obs, 0))  # Empty if no singlets

    # Combine singlet and clique features
    if clique_vectors:
        X_cliques = np.column_stack(clique_vectors)  # Stack clique feature vectors
    else:
        X_cliques = np.empty((fm.n_obs, 0))  # Empty if no cliques

    X = np.hstack([X_singlets, X_cliques]) if X_singlets.size and X_cliques.size else (X_singlets if X_singlets.size else X_cliques)

    # Create feature map
    feature_names = singlets + clique_names
    feature_map = {f"f{i}": name for i, name in enumerate(feature_names)}

    if verbose:
        print('expressed regulators:', len(feature_map))

    return y, X, feature_map


CROSS_MODALITY_MODES = ('act_exp', 'exp_act', 'actCOP_exp', 'expCOP_act')

# Inputs shared by all target genes of a run. Set once per process by _init_worker: in the main process when
# running serially, and in each pool worker (inherited through fork, so the data is not copied per task).
_RUN = {}


def _init_worker(run_inputs):
    _RUN.clear()
    _RUN.update(run_inputs)


def fitTarget(model_mode, target_gene, run_inputs):
    """
    Train the model of one target gene in one model mode ('<predictor omics>_<target omics>', 'COP' = TF complexes).
    run_inputs: dict with base_eGRN, cliques, params, min_target_sum and 'matrices' {'within'|'cross': (expression, activity)}.
    Returns (importance scores, rank deviation, evals, (data_mean, train_mae, test_mae, test_mae_std, train_mae_std)),
    or None if the target is skipped.
    """
    base_eGRN = run_inputs['base_eGRN']
    # cells: the aligned shared cells for cross-modality modes, all cells of the modality otherwise
    expr_m, act_m = run_inputs['matrices']['cross' if model_mode in CROSS_MODALITY_MODES else 'within']
    predictor_m = expr_m if model_mode.startswith('exp') else act_m
    target_m    = expr_m if model_mode.endswith('_exp') else act_m

    # set target gene name
    target = [target_gene]
    print(target)

    # get necessary data: predictors from the predictor layer, target from the target layer
    try:
        if 'COP' in model_mode:
            y, X, feature_map = getTargetAndPredictorExpressionWithCliques(predictor_m, base_eGRN, target, run_inputs['cliques'], random_state=40, verbose=True)
        else:
            y, X, feature_map = getTargetAndPredictorExpression(predictor_m, base_eGRN, target, random_state=40, verbose=True)
        if target_m is not predictor_m:
            y = getTarget(target_m, target)
    except Exception as e:
        print('warning: ', target_gene, 'not found:', repr(e))
        return None

    # Some extra filters, to avoid features with too little counts
    min_target_sum = run_inputs['min_target_sum']
    if min_target_sum is not None and y.sum() < min_target_sum:
        print('skip',  target_gene, 'for number of counts')
        return None

    if len(X) == 0 or len(X[0]) == 0:
        print('skip',  target_gene, 'for number of predictors')
        return None

    # initalize model
    model = ModelGRN(X, y, feature_map, run_inputs['params'])
    # prepare train-test split for model
    model.makeTrainTestSplit()
    # train model
    model.trainModelCV()
    return (model.mapped_importance_scores, model.importance_scores_stdrnk, model.evals_result,
            (model.data_mean, model.train_mae, model.test_mae, model.test_mae_std, model.train_mae_std))


def _save_chunk_pickle(obj, path):
    """Write a gzip-compressed pickle atomically: to a temporary file that is renamed once complete, so a job killed
    while writing (e.g. at its walltime) leaves no truncated file under the final name."""
    tmp = path + '.part'
    with open(tmp, 'wb') as raw, gzip.GzipFile(filename=path, mode='wb', fileobj=raw) as file:
        pickle.dump(obj, file)
    os.replace(tmp, path)


def _fit_target_task(task):
    """Pool task: run fitTarget with its printed output captured, so the log stays in gene order."""
    model_mode, target_gene = task
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        result = fitTarget(model_mode, target_gene, _RUN)
    return target_gene, result, log.getvalue()


if __name__ == '__main__':
    # This is the main function. Following it will execute step-by-step all necessary steps to make an GRN XGBoost model.
    # directory 
    # change the path if you want to input other data (or set GRNFORGE_CONFIG, see run_config.py)
    from run_config import load_run_config
    config = load_run_config()
    model_folder = 'models/'
    data_folder        = 'data/test/'
    geneactivity_adata_path = 'PBMC10k_gene_activity_matrix_testing.h5ad'
    expression_adata_path = 'PBMC10k_gex_normalized_log1p_testing.h5ad'
    baseGRN_path = 'baseGRN_500k.pickle'
    clique_path = 'TF_PPI_filtered_cliques.pkl'

    base_grn_path     = config.get('base_grn', model_folder + baseGRN_path)
    expression_path   = config.get('expression_h5ad', data_folder + expression_adata_path)
    geneactivity_path = config.get('geneactivity_h5ad', data_folder + geneactivity_adata_path)
    cliques_path      = config.get('cliques', data_folder + clique_path)

    # Define the path where the resutls shoudl be saved
    base_result_path = os.path.join(config.get('stage3_results', 'results/human_PBMC_10x_10k/GRN_test_runs/'), '')
    
    # Define a unique run name, so that different settings will not overwrite each other
    run_name         = config.get('run_name', 'run_1') + '/'
    # resume=True skips chunks whose output is complete, so an interrupted run can be continued by re-running it
    resume           = bool(config.get('resume', False))

        # Set all parameters for the XGBoost regression    
    
    params = {
    "booster": "gbtree",          # Model type ('gbtree', 'gblinear', 'dart', 'gpu_hist')
    "objective": "reg:squarederror",  # Regression loss squarederror
    "learning_rate": 0.1,         # Step size shrinkage (alias: eta)
    "max_depth": 1,               # Maximum depth of a tree
    "min_child_weight": 1,        # Minimum sum of instance weight (hessian) in a child
    "gamma": 0,                   # Minimum loss reduction required to make a split
    "subsample": 0.8,             # Subsample ratio of the training instances
    "colsample_bytree": 0.8,      # Subsample ratio of columns when constructing each tree
    "colsample_bylevel": 1,       # Subsample ratio of columns for each split
    "colsample_bynode": 1,        # Subsample ratio of columns for each tree node
    "lambda": 1,                  # L2 regularization term on weights
    "alpha": 0.8,                   # L1 regularization term on weights
    "tree_method": "auto",        # Tree construction algorithm
    "device": "cpu",   
    "scale_pos_weight": 1,        # Balancing of positive and negative weights
    "eval_metric": "mae",        # Evaluation metric ('rmse', 'mae', etc.)   => I use this as I do not want to have uninterpretable resutls when dooing root over [0.1] intervall compared to > 1 
    "nthread": -1,                # Number of parallel threads (-1 = use all cores)
    "seed": 41,                    # Random seed
    }
    
    # import the base_eGRN as pickle
    with open(base_grn_path, 'rb') as handle:
        base_eGRN = pickle.load(handle)

    # import the expression data
    expression_adata   = ad.read_h5ad(expression_path)
    geneactivity_adata = ad.read_h5ad(geneactivity_path)

    # Filter only for genes found in both modalities
    # (sorted: a set's order depends on the per-process hash seed, and the gene order sets the feature column order)
    overlapping_genes  = sorted(set(expression_adata.var_names).intersection(set(geneactivity_adata.var_names)))
    expression_adata_i = expression_adata[:, overlapping_genes].copy()
    geneactivity_adata_i = geneactivity_adata[:, overlapping_genes].copy()

    # The cross-modality modes take X from one matrix and y from the other, so both must hold the same cells
    # in the same row order. Build that aligned pair once; the same-modality modes keep all cells of their modality.
    common_cells         = expression_adata_i.obs_names.intersection(geneactivity_adata_i.obs_names, sort=False)
    expression_adata_x   = expression_adata_i[common_cells, :].copy()
    geneactivity_adata_x = geneactivity_adata_i[common_cells, :].copy()
    assert list(expression_adata_x.obs_names) == list(geneactivity_adata_x.obs_names)
    

    
    ## Train all models 

    model_modes = ['exp_exp', 'expCOP_exp',  'expCOP_act', 'act_act', 'exp_act', 'act_exp', 'actCOP_exp', 'actCOP_act']
    n_gt = len(overlapping_genes)
    step = 1000
    # Optional minimum summed target signal (e.g. 500); targets below it are skipped. None = no filter,
    # which is what the pipeline has effectively always done (the old check printed 'skip' but never skipped).
    min_target_sum = None

    # Target genes are trained in parallel worker processes, one single-threaded XGBoost model each: for these small
    # models that is much faster than one multi-threaded model at a time, and the results are bit-identical
    # (XGBoost's CPU training does not depend on the thread count). None = one worker per available CPU core.
    n_workers = None
    if n_workers is None:
        n_workers = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()

    # import the cliques (putative TF-TF cooperation complexes)
    with gzip.open(cliques_path, "rb") as file:
        cliques = pickle.load(file)

    run_inputs = {
        'base_eGRN':      base_eGRN,
        'cliques':        cliques,
        'params':         dict(params, nthread=1) if n_workers > 1 else params,
        'min_target_sum': min_target_sum,
        'matrices': {
            'within': (FeatureMatrix(expression_adata_i, to_csc=True),  FeatureMatrix(geneactivity_adata_i, to_csc=True)),
            'cross':  (FeatureMatrix(expression_adata_x, to_csc=True),  FeatureMatrix(geneactivity_adata_x, to_csc=True)),
        },
    }
    print(f"Training with {n_workers} worker process(es)")
    if n_workers > 1:
        # workers are started before any model is trained here, so they do not inherit a used OpenMP thread pool
        pool = multiprocessing.Pool(n_workers, initializer=_init_worker, initargs=(run_inputs,))
        run_tasks = lambda tasks: pool.imap(_fit_target_task, tasks)
    else:
        pool = None
        _init_worker(run_inputs)
        run_tasks = lambda tasks: map(_fit_target_task, tasks)

    # (model mode, first gene, last gene) per chunk; chunk_end is inclusive, as in the pickle file names
    chunks = [(model_mode, i, min(i + step - 1, n_gt - 1)) for model_mode in model_modes for i in range(0, n_gt, step)]
    chunk_prefix = lambda model_mode, chunk_start, chunk_end: (base_result_path+run_name+'/model_'+model_mode+'/model_'
                                                               +str(chunk_start)+'_'+str(chunk_end)+'_')
    if resume:
        # a chunk is complete when its last file, the predictive performance, exists (files are written atomically)
        n_chunks = len(chunks)
        chunks = [c for c in chunks if not os.path.exists(chunk_prefix(*c) + 'predictive_performance.pkl')]
        print(f"resume: {n_chunks - len(chunks)} of {n_chunks} chunks already complete, {len(chunks)} to run")
    # All chunks of all modes go through the pool as one stream, so workers do not wait at the end of each chunk.
    # Results come back in task order, so every chunk's dictionaries are filled in the same order as a serial run.
    results = run_tasks([(model_mode, target_gene) for model_mode, chunk_start, chunk_end in chunks
                         for target_gene in overlapping_genes[chunk_start:chunk_end + 1]])

    for model_mode, chunk_start, chunk_end in chunks:
        # Fresh result dictionaries per chunk, so each pickle holds exactly this mode's chunk
        TG_models_exp_exp_scores                = {}
        TG_models_exp_exp_scores_rank_deviation = {}
        TG_models_exp_exp_evals                 = {}
        TG_models_exp_exp_pred_performance      = {}
        print('-----------------------------------------------------------')
        print(f"Running the model {model_mode}: {chunk_start}-{chunk_end}")
        print('------------------------------------------------------------')
        a=datetime.utcnow()

        for _ in range(chunk_end - chunk_start + 1):
            target_gene, result, log = next(results)
            sys.stdout.write(log)
            if result is None:
                continue
            (TG_models_exp_exp_scores[target_gene], TG_models_exp_exp_scores_rank_deviation[target_gene],
             TG_models_exp_exp_evals[target_gene], TG_models_exp_exp_pred_performance[target_gene]) = result

        b=datetime.utcnow()
        print(b-a)   # time until this chunk's last result arrived (the next chunk may already have started)

        # Create the directory if it doesn't exist
        if not os.path.exists(base_result_path+run_name+'/model_'+model_mode+'/'):
            os.makedirs(base_result_path+run_name+'/model_'+model_mode+'/')

        # print(TG_models_exp_exp_scores)
        # print(base_result_path+run_name+'/model_'+model_mode+'/')

        # Save the results to pickle files (gzip-compressed, each written atomically; predictive performance last,
        # since resume treats a chunk as complete once that file exists)
        prefix = chunk_prefix(model_mode, chunk_start, chunk_end)
        _save_chunk_pickle(TG_models_exp_exp_scores,                prefix + 'scores.pkl')
        _save_chunk_pickle(TG_models_exp_exp_scores_rank_deviation, prefix + 'scores_rank_deviation.pkl')
        _save_chunk_pickle(TG_models_exp_exp_evals,                 prefix + 'evals.pkl')
        _save_chunk_pickle(TG_models_exp_exp_pred_performance,      prefix + 'predictive_performance.pkl')

    if pool is not None:
        pool.close()
        pool.join()
