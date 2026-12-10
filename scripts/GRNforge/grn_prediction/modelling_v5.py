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
from sys import argv
import pandas as pd
import seaborn as sns
import matplotlib as plt
import anndata as ad
import sklearn.metrics
import scanpy as sc
import importlib
import pickle
import gzip
from baseGRN import EnhancerGRN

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
        for train_index, test_index in kf.split(self.X_train):
            X_train_fold, X_test_fold = self.X_train[train_index], self.X_train[test_index]
            y_train_fold, y_test_fold = self.y_train[train_index], self.y_train[test_index]
            
            # Create DMatrix for this fold
            dtrain = xgb.DMatrix(X_train_fold, label=y_train_fold)
            dtest = xgb.DMatrix(X_test_fold, label=y_test_fold)
            
            num_round = self.num_training_rounds
            watchlist = [(dtrain, "train"), (dtest, "eval")]
            
            # Train the model
            model = xgb.train(self.params, dtrain, num_round, evals=watchlist, early_stopping_rounds=20, evals_result=self.evals_result, verbose_eval=False)
            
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
        #num_folds = len(kf.split(self.X_train))
        num_folds = sum(1 for _ in kf.split(self.X_train))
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

def getTargetAndPredictorExpression(adata, base_eGRN, targets, random_state=42, verbose=True):
    """
    Extract the corresponding features from an adata and returns a matrix.
    Right now, the target should only be one gene, and predictors can be multiple genes.
    This step adds extra computational demands, but it is recomended to do this only for potential TFs to 
    keep the regression as clean as possible. Doing it e.g. like SCENIC causes problems when a TF is predictive (e..g when TF1 regulates TF2 but
    not vice versa, they are both predictive for each other, but TF2-TF1 regression would take away importance score from a true predictor, therefore
    weakening the power when looking at regulatory interactions only. 
    """
    # prepare target gene
    print(len(adata.obs_names))
    filtered_adata = adata[:, adata.var.index.isin(targets)]
    y = filtered_adata.X.toarray()

    if verbose == True:
        print('potential regulators:', len(base_eGRN.tg_tf_map[targets[0]]))

    # copy, so removing the target does not edit the base GRN shared by all modes
    potential_regulators = set(base_eGRN.tg_tf_map[targets[0]])
    # remove target if necessary
    potential_regulators.discard(targets[0])

    filtered_adata = adata[:, adata.var.index.isin(potential_regulators)]
    X              = filtered_adata.X.toarray()

    if verbose == True:
        print('expressed regulators:', len(X[0]))
    feature_map = {f"f{i}": name for i, name in enumerate(list(filtered_adata.var.index))}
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
    """

    # control for too large cliques
    if maxCliqueSize != None:
        cliques = [clique for clique in cliques if len(clique) <= maxCliqueSize]

    # Prepare target gene
    print(len(adata.obs_names))
    filtered_adata = adata[:, adata.var.index.isin(targets)]
    y = filtered_adata.X.toarray()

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
        clique = sorted(tf for tf in clique if tf in adata.var.index)  # Ignore TFs not in adata; sorted for a fixed column order
        if len(clique) > 1:  # Only consider valid cliques
            clique_matrix = adata[:, clique].X.toarray()

            # Sum only if at least one gene in the clique has nonzero expression
            if np.any(clique_matrix):
                clique_name = "~".join(clique)  # Sorted to ensure consistency
                clique_names.append(clique_name)
                clique_vectors.append(clique_matrix.sum(axis=1))  # Sum across rows (cells)
                tf_in_clique.update(clique)

    # Candidate regulators not represented by a complex feature, sorted so the feature order is reproducible
    singlets = sorted(potential_regulators - tf_in_clique)

    # Keep only singlets that are in adata and have nonzero expression
    singlets = [tf for tf in singlets if tf in adata.var.index and np.any(adata[:, tf].X.A)]

    # Retrieve expression for singlet regulators
    if singlets:
        filtered_adata = adata[:, singlets]
        X_singlets = filtered_adata.X.toarray()
    else:
        X_singlets = np.empty((adata.shape[0], 0))  # Empty if no singlets

    # Combine singlet and clique features
    if clique_vectors:
        X_cliques = np.column_stack(clique_vectors)  # Stack clique feature vectors
    else:
        X_cliques = np.empty((adata.shape[0], 0))  # Empty if no cliques

    X = np.hstack([X_singlets, X_cliques]) if X_singlets.size and X_cliques.size else (X_singlets if X_singlets.size else X_cliques)

    # Create feature map
    feature_names = singlets + clique_names
    feature_map = {f"f{i}": name for i, name in enumerate(feature_names)}

    if verbose:
        print('expressed regulators:', len(feature_map))

    return y, X, feature_map



if __name__ == '__main__':
    # This is the main function. Following it will execute step-by-step all necessary steps to make an GRN XGBoost model.
    # directory 
    # change the path if you want to input other data
    model_folder = 'models/'
    data_folder        = 'data/test/'
    geneactivity_adata_path = 'PBMC10k_gene_activity_matrix_testing.h5ad'
    expression_adata_path = 'PBMC10k_gex_normalized_log1p_testing.h5ad'
    baseGRN_path = 'baseGRN_500k.pickle'
    clique_path = 'TF_PPI_filtered_cliques.pkl'

    # Define the path where the resutls shoudl be saved
    base_result_path = 'results/human_PBMC_10x_10k/GRN_test_runs/'
    
    # Define a unique run name, so that different settings will not overwrite each other
    run_name         = 'run_1/'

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
    with open(model_folder + baseGRN_path, 'rb') as handle:
        base_eGRN = pickle.load(handle)

    # import the expression data
    expression_adata   = ad.read_h5ad(data_folder + expression_adata_path)
    geneactivity_adata = ad.read_h5ad(data_folder + geneactivity_adata_path)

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
    for model_mode in model_modes:
        # cells used by this mode: the aligned shared cells for cross-modality modes, all cells otherwise
        if model_mode in ('act_exp', 'exp_act', 'actCOP_exp', 'expCOP_act'):
            expr_m, act_m = expression_adata_x, geneactivity_adata_x
        else:
            expr_m, act_m = expression_adata_i, geneactivity_adata_i

        for i in range(0, n_gt, step):
            chunk_start = i
            chunk_end = i + step - 1   # inclusive, as in the pickle file names

            if chunk_end >= n_gt :
                chunk_end = n_gt-1

            # Fresh result dictionaries per chunk, so each pickle holds exactly this mode's chunk
            TG_models_exp_exp_scores                = {}
            TG_models_exp_exp_scores_rank_deviation = {}
            TG_models_exp_exp_evals                 = {}
            TG_models_exp_exp_pred_performance      = {}
            print('-----------------------------------------------------------')
            print(f"Running the model {model_mode}: {chunk_start}-{chunk_end}")
            print('------------------------------------------------------------')    
            ##  Define model specific properties. As the logic is always the same, I only put detailed comments to the first
            a=datetime.utcnow()
            

            if model_mode == 'expCOP_exp' or model_mode == 'actCOP_exp':
                
                # import the cliques (putative TF-TF cooperation complexes)
                with gzip.open(data_folder + clique_path, "rb") as file: 
                    cliques = pickle.load(file)        

                # next, prepare the modified feature matrices to only contain TFs that are presumed regulators specified in the baseGRN
                for target_gene in expr_m.var_names[chunk_start:chunk_end + 1]:#base_eGRN.TF_set: 

                    # Remove if not exist 
                    if target_gene not in expr_m.var_names:
                        print(target_gene, 'not found')
                        continue

                    # set target gene name
                    target = [target_gene]
                    print(target)

                    # get necessary data
                    c=datetime.utcnow()

                    if model_mode == 'expCOP_exp':
                        try:
                            y, X, feature_map   = getTargetAndPredictorExpressionWithCliques(expr_m, base_eGRN, target, cliques, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                            
                    if model_mode == 'actCOP_exp':
                        # get predictors from expression layer
                        try:
                            print('before', len(act_m.obs_names))
                            y_not_used, X, feature_map   = getTargetAndPredictorExpressionWithCliques(act_m, base_eGRN, target, cliques, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                        # get target from expression layer
                        try:
                            y, X_not_used, feature_map_not_used   = getTargetAndPredictorExpression(expr_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue

        
                    # make the regression model
                    d=datetime.utcnow()

                    # Some extra filters, to avoid features with too little counts
                    if min_target_sum is not None and y.sum() < min_target_sum:
                        print('skip',  target_gene, 'for number of counts')
                        continue

                    if len(X) == 0 or len(X[0]) == 0:
                        print('skip',  target_gene, 'for number of predictors')
                        continue
                    # initalize model
                    model = ModelGRN(X,y,feature_map, params)
                    # # prepare train-test split for model
                    model.makeTrainTestSplit()
                    # # train model
                    model.trainModelCV()
                    TG_models_exp_exp_scores[target_gene]                = model.mapped_importance_scores
                    TG_models_exp_exp_scores_rank_deviation[target_gene] = model.importance_scores_stdrnk
                    TG_models_exp_exp_evals[target_gene]                 = model.evals_result
                    TG_models_exp_exp_pred_performance[target_gene]      = (model.data_mean, model.train_mae, model.test_mae, model.test_mae_std, model.train_mae_std)                    
                        
            
            if model_mode == 'exp_exp' or model_mode == 'act_exp':
            
                for target_gene in expr_m.var_names[chunk_start:chunk_end + 1]:#base_eGRN.TF_set: 

                    # Remove if not exist 
                    if target_gene not in expr_m.var_names:
                        print(target_gene, 'not found')
                        continue

                    # set target gene name
                    target = [target_gene]
                    print(target)

                    # get necessary data
                    c=datetime.utcnow()

                    if model_mode == 'exp_exp':
                        try:
                            y, X, feature_map   = getTargetAndPredictorExpression(expr_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                    if model_mode == 'act_exp':
                        # get predictors from expression layer
                        try:
                            print('before', len(act_m.obs_names))
                            y_not_used, X, feature_map   = getTargetAndPredictorExpression(act_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                        # get target from expression layer
                        try:
                            y, X_not_used, feature_map_not_used   = getTargetAndPredictorExpression(expr_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue

                    # # regression model
                    d=datetime.utcnow()

                    if min_target_sum is not None and y.sum() < min_target_sum:
                        print('skip',  target_gene, 'for number of counts')
                        continue

                    if len(X) == 0 or len(X[0]) == 0:
                        print('skip',  target_gene, 'for number of predictors')
                        continue

                    model = ModelGRN(X,y,feature_map, params)
                    # # prepare train-test split for model
                    model.makeTrainTestSplit()
                    # # train model
                    model.trainModelCV()
                    TG_models_exp_exp_scores[target_gene]                = model.mapped_importance_scores
                    TG_models_exp_exp_scores_rank_deviation[target_gene] = model.importance_scores_stdrnk
                    TG_models_exp_exp_evals[target_gene]                 = model.evals_result
                    TG_models_exp_exp_pred_performance[target_gene]      = (model.data_mean, model.train_mae, model.test_mae, model.test_mae_std, model.train_mae_std)                    
                            
            if model_mode == 'act_act' or model_mode == 'exp_act':
            
                for target_gene in act_m.var_names[chunk_start:chunk_end + 1]:#base_eGRN.TF_set: 
                    # Remove if not exist 
                    if target_gene not in act_m.var_names:
                        print(target_gene, 'not found')
                        continue

                    # set target gene name
                    target = [target_gene]
                    print(target)

                    # get necessary data
                    c=datetime.utcnow()

                    if model_mode == 'act_act':
                        try:
                            y, X, feature_map   = getTargetAndPredictorExpression(act_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                    if model_mode == 'exp_act':
                        # get predictors from expression layer
                        try:
                            y_not_used, X, feature_map   = getTargetAndPredictorExpression(expr_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                        # get target from expression layer
                        try:
                            y, X_not_used, feature_map_not_used   = getTargetAndPredictorExpression(act_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue

                
                    # # regression model
                    d=datetime.utcnow()

                    if min_target_sum is not None and y.sum() < min_target_sum:
                        print('skip',  target_gene, 'for number of counts')
                        continue

                    if len(X) == 0 or len(X[0]) == 0:
                        print('skip',  target_gene, 'for number of predictors')
                        continue

                    model = ModelGRN(X,y,feature_map, params)
                    # # prepare train-test split for model
                    model.makeTrainTestSplit()
                    # # train model
                    model.trainModelCV()
                    TG_models_exp_exp_scores[target_gene]                = model.mapped_importance_scores
                    TG_models_exp_exp_scores_rank_deviation[target_gene] = model.importance_scores_stdrnk
                    TG_models_exp_exp_evals[target_gene]                 = model.evals_result
                    TG_models_exp_exp_pred_performance[target_gene]      = (model.data_mean, model.train_mae, model.test_mae, model.test_mae_std, model.train_mae_std)
                    

                    print(d-c)
                b=datetime.utcnow()
                print(b-a)
                
            if model_mode == 'actCOP_act' or model_mode == 'expCOP_act':

                # import the cliques
                with gzip.open(data_folder + clique_path, "rb") as file:  # 'wb' means write in binary mode
                    cliques = pickle.load(file)        

                
                for target_gene in act_m.var_names[chunk_start:chunk_end + 1]:#base_eGRN.TF_set: 
                    # Remove if not exist 
                    if target_gene not in act_m.var_names:
                        print(target_gene, 'not found')
                        continue

                    # set target gene name
                    target = [target_gene]
                    print(target)

                    # get necessary data
                    c=datetime.utcnow()
                    print(len(act_m.obs), len(expr_m.obs))

                    if model_mode == 'actCOP_act':
                        try:
                            y, X, feature_map   = getTargetAndPredictorExpressionWithCliques(act_m, base_eGRN, target, cliques, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                    if model_mode == 'expCOP_act':
                        # get predictors from expression layer
                        try:
                            y_not_used, X, feature_map   = getTargetAndPredictorExpressionWithCliques(expr_m, base_eGRN, target, cliques, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue
                        # get target from expression layer
                        try:
                            y, X_not_used, feature_map_not_used   = getTargetAndPredictorExpression(act_m, base_eGRN, target, random_state=40, verbose=True)
                        except Exception as e:
                            print('warning: ',target_gene, 'not found:', repr(e))
                            continue

                    # print(X.shape[0], y.shape[0])
                    # if X.shape[0] != y.shape[0]:
                    #     print(X.shape[0], y.shape[0], 'skip')
                    #     continue
                    
                    # # regression model
                    d=datetime.utcnow()

                    if min_target_sum is not None and y.sum() < min_target_sum:
                        print('skip',  target_gene, 'for number of counts')
                        continue

                    if len(X) == 0 or len(X[0]) == 0:
                        print('skip',  target_gene, 'for number of predictors')
                        continue

                    model = ModelGRN(X,y,feature_map, params)
                    # # prepare train-test split for model
                    model.makeTrainTestSplit()
                    # # train model
                    model.trainModelCV()
                    TG_models_exp_exp_scores[target_gene]                = model.mapped_importance_scores
                    TG_models_exp_exp_scores_rank_deviation[target_gene] = model.importance_scores_stdrnk
                    TG_models_exp_exp_evals[target_gene]                 = model.evals_result
                    TG_models_exp_exp_pred_performance[target_gene]      = (model.data_mean, model.train_mae, model.test_mae, model.test_mae_std, model.train_mae_std)
                    

                    print(d-c)
                b=datetime.utcnow()
                print(b-a)


            # Create the directory if it doesn't exist
            if not os.path.exists(base_result_path+run_name+'/model_'+model_mode+'/'):
                os.makedirs(base_result_path+run_name+'/model_'+model_mode+'/')

            # print(TG_models_exp_exp_scores)
            # print(base_result_path+run_name+'/model_'+model_mode+'/')

            # Save the results to pickle files        
            path_to_save = base_result_path+run_name+'/model_'+model_mode+'/model_'+str(chunk_start)+'_'+str(chunk_end)+'_'+'scores.pkl'
            with gzip.open(path_to_save, "wb") as file:  # 'wb' means write in binary mode
                pickle.dump(TG_models_exp_exp_scores, file)
            path_to_save = base_result_path+run_name+'/model_'+model_mode+'/model_'+str(chunk_start)+'_'+str(chunk_end)+'_'+'scores_rank_deviation.pkl'
            with gzip.open(path_to_save, "wb") as file:  # 'wb' means write in binary mode
                pickle.dump(TG_models_exp_exp_scores_rank_deviation, file)
            path_to_save = base_result_path+run_name+'/model_'+model_mode+'/model_'+str(chunk_start)+'_'+str(chunk_end)+'_'+'evals.pkl'
            with gzip.open(path_to_save, "wb") as file:  # 'wb' means write in binary mode
                pickle.dump(TG_models_exp_exp_evals, file)    
            path_to_save = base_result_path+run_name+'/model_'+model_mode+'/model_'+str(chunk_start)+'_'+str(chunk_end)+'_'+'predictive_performance.pkl'
            with gzip.open(path_to_save, "wb") as file:  # 'wb' means write in binary mode
                pickle.dump(TG_models_exp_exp_pred_performance, file)


