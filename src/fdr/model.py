#  Copyright (c) 2026 Parallel Squared Technology Institute
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""The model behind every score and q-value JMod reports: the cross-validated
classifier (score_model), JMod's target-decoy q-values and PEP, the model's
input matrix and its feature importance.  It knows nothing of what it scores:
fdr_precursor, fdr_plexset and fdr_channel build the features and call it."""

import numpy as np
import pandas as pd
import tqdm
import xgboost as xgb
from sklearn import preprocessing
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPClassifier

from src import config
from src.fdr.report import IMPORTANCE_COLUMN, IMPORTANCE_SPREAD_COLUMN
from src.logger import logger
from src.utils.errors import JModError


def estimate_pep(scores, is_decoy):
    """Estimate Posterior Error Probability via isotonic regression.

    Fits a non-decreasing decoy probability curve over the score distribution.
    PEP = decoy_prob / (1 - decoy_prob), clamped to [0, 1].
    """
    order = np.argsort(-scores, kind='stable')  # descending
    labels = is_decoy[order].astype(float)  # decoy=1, target=0

    ir = IsotonicRegression(y_min=0, y_max=1, increasing=True)
    fitted = ir.fit_transform(np.arange(len(labels)), labels)

    pep = fitted / (1 - fitted + 1e-10)
    pep = np.clip(pep, 0, 1)

    # Map back to original order
    result = np.empty_like(pep)
    result[order] = pep
    return result


class model_instance():
    def __init__(self,model_type):
        self.mode_type = model_type
        
    def predict(self,X):
        pred = self.__predict_fn__(X)
        #First column of pred is target probabilities and second column is decoys
        #If for some reason there were no decoys in one of the training folds
        #only a single column is returned. Handle this case...
        if len(pred.shape)==2:
            if pred.shape[1]==2:
                output = pred[:,1]
            else:
                output = pred[:,0]
        else:
            output = pred
        return output
        
        
# score_model's cross-validation folds: fewer rows than this cannot be split
# into them, so nothing can be scored
CV_FOLDS = 5
# Below this many decoys the q-values are coarse (the smallest is 1 / the rows
# ahead of the first decoy): still scored, with a warning.  The channel FDR and
# the plex-set scoring keep their own (fdr_channel.MIN_DECOYS,
# fdr_plexset.MIN_DECOYS)
MIN_DECOYS = 100


class score_model():
    """*xgb_params* override the XGBoost parameters below; *xgb_rounds* is
    run_model's boosting rounds and *xgb_refit_rounds* run_model_filtered's
    (default: *xgb_rounds*).  The channel FDR sets all three
    (fdr_channel.XGB_PARAMS); the precursor scoring keeps these."""

    def __init__(self,model_type,n_splits=5,xgb_params=None,xgb_rounds=500,xgb_refit_rounds=None):
        self.model_type=model_type
        self.n_splits = n_splits
        self.xgb_params = dict(xgb_params or {})
        self.xgb_rounds = xgb_rounds
        self.xgb_refit_rounds = xgb_rounds if xgb_refit_rounds is None else xgb_refit_rounds
                
    def run_model(self,X,y,sample_weight=None,groups=None,train_mask=None):
        """Out-of-fold predictions for every row of *X*.  With *train_mask*,
        only its rows are trained on; the others are still predicted, by the
        fold that holds them out."""
        # logger.info(f"{config.tree_max_depth}")
        if self.model_type=="rf":
            
            ### Random Forest
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    m.model = RandomForestClassifier(n_estimators = 200,max_depth=config.tree_max_depth,n_jobs=-1, random_state=config.RANDOM_SEED)
                    m.model.fit(X,y,sample_weight=sample_weight)
                    m.__predict_fn__ = m.model.predict_proba

                    return m
                
            # self.model = fit_model(X,y)
            
        
        elif self.model_type=="lda":
            
            ## Linear Disriminant Analysis
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    m.model = LinearDiscriminantAnalysis()
                    m.model.fit(X,y)
                    m.__predict_fn__ = m.model.predict_proba
                    return m
                
            # self.model = fit_model(X,y)
            
            
        elif self.model_type == "xg":
            
            ## XGBoost
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    dTrain = xgb.DMatrix(X,y,weight=sample_weight,feature_names=list(X.columns))
                    # param = {
                    #     'max_depth': config.tree_max_depth, 
                    #     'eta': .1, 
                    #     'objective': 'binary:logistic',}
                    param = {
                        # 'max_depth': config.tree_max_depth, 
                        # 'eta': .1, 
                        # 'objective': 'binary:logistic',
                        
                        'objective': 'binary:logistic',  
                         'eval_metric': 'aucpr',    
                         'eta': 0.1,
                         'max_depth': 10,          
                         'subsample': 0.8,
                         'colsample_bytree': 0.8,   
                         'tree_method': 'hist',         
                         'nthread': -1,                   
                         'seed': config.RANDOM_SEED,
                         'min_child_weight': .5,
                         **self.xgb_params
                        }

                    # param['nthread'] = 4
                    # param['eval_metric'] = 'pre'
                    
                    m.model = xgb.train(param, dtrain=dTrain,num_boost_round=self.xgb_rounds)
                    def xg_predict(X):
                        X_convert = xgb.DMatrix(X,feature_names=list(X.columns))
                        return m.model.predict(X_convert)
                    m.__predict_fn__ = xg_predict
                    
                    return m
                
            # self.model = fit_model(X,y)
        
            
        elif self.model_type == "nn":
            columns = X.columns
            X = pd.DataFrame(preprocessing.StandardScaler().fit(X).transform(X),columns=columns)
            ## Neural network
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    # m.model = MLPClassifier((32,16,8,4),activation="relu")
                    m.model = MLPClassifier((20,20,4),activation="relu")
                    m.model.fit(X,y)
                    m.__predict_fn__ = m.model.predict_proba
                    return m
                
        else:
            raise JModError("Unsupported model type")
        
        trained = np.ones(len(y), bool) if train_mask is None else np.asarray(train_mask, bool)
        n_positive = int(np.asarray(y)[trained].sum())
        logger.info(f"Total samples: {int(trained.sum())}, Positive: {n_positive}, "
                    f"Negative: {int(trained.sum()) - n_positive}")

        kf = KFold(n_splits=self.n_splits,shuffle=True, random_state = config.RANDOM_SEED)
        k_orders = [i for i in kf.split(X,y)]
        rev_order = np.argsort(np.concatenate([i[1] for i in k_orders], ), kind='stable') # collapse test sets and get order

        if groups is not None:
            unique_groups = np.unique(groups)
            if len(unique_groups) < 5:
                logger.warning(f"Warning: Only {len(unique_groups)} unique groups for 5-fold CV. Using KFold instead.")
                gfk = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
            else:
                gfk = GroupKFold(n_splits=5)
        
            #k_orders = [i for i in kf.split(X,y)] old way
            k_orders = [i for i in gfk.split(X, y, groups=groups)]
            rev_order = np.argsort(np.concatenate([i[1] for i in k_orders]), kind='stable') # collapse test sets and get order
            
            # permutation = np.random.permutation(len(X))
            # X_shuffled = X.iloc[permutation]
            # y_shuffled = y[permutation]
            # groups_shuffled = np.array(self.groups)[permutation]
            # k_orders = [i for i in gfk.split(X_shuffled,y_shuffled,groups=groups_shuffled)]
            # rev_order = np.argsort(np.concatenate([i[1] for i in k_orders])) # collapse test sets and get order

        self.models = []
        self.predictions=[]
        for model_idx, (train_idx, test_idx) in enumerate(tqdm.tqdm(k_orders)):
            train_idx = train_idx[trained[train_idx]]
            X_train = X.iloc[train_idx]
            y_train = y[train_idx]
            weights = sample_weight[train_idx] if sample_weight is not None else None
            m = fit_model(X_train, y_train, sample_weight=weights, idx=model_idx)
            self.models.append(m)
            self.predictions.append(m.predict(X.iloc[test_idx]))

        return np.concatenate(self.predictions)[rev_order]

    def run_model_filtered(self, X, y, keep_mask, y_filtered, sample_weight=None, groups=None):
        """Train with per-fold filtering: CV folds on full data, filter/relabel training portion only.

        For each CV fold:
          - Take the training indices from the full dataset
          - Apply keep_mask to retain only selected training samples
          - Use y_filtered (with negative-mined labels) for training
          - Predict on the FULL test split (unfiltered, unbiased)
        """
        if self.model_type=="rf":
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    m.model = RandomForestClassifier(n_estimators = 200,max_depth=config.tree_max_depth,n_jobs=-1, random_state=config.RANDOM_SEED)
                    m.model.fit(X,y,sample_weight=sample_weight)
                    m.__predict_fn__ = m.model.predict_proba
                    return m
        elif self.model_type=="lda":
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    m.model = LinearDiscriminantAnalysis()
                    m.model.fit(X,y)
                    m.__predict_fn__ = m.model.predict_proba
                    return m
        elif self.model_type == "xg":
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    dTrain = xgb.DMatrix(X,y,weight=sample_weight,feature_names=list(X.columns))
                    param = {
                        'objective': 'binary:logistic',
                         'eval_metric': 'aucpr',
                         'eta': 0.1,
                         'max_depth': 10,
                         'subsample': 0.8,
                         'colsample_bytree': 0.8,
                         'tree_method': 'hist',
                         'nthread': -1,
                         'seed': config.RANDOM_SEED,
                         'min_child_weight': .5,
                         **self.xgb_params
                        }
                    m.model = xgb.train(param, dtrain=dTrain,num_boost_round=self.xgb_refit_rounds)
                    def xg_predict(X):
                        X_convert = xgb.DMatrix(X,feature_names=list(X.columns))
                        return m.model.predict(X_convert)
                    m.__predict_fn__ = xg_predict
                    return m
        elif self.model_type == "nn":
            columns = X.columns
            X = pd.DataFrame(preprocessing.StandardScaler().fit(X).transform(X),columns=columns)
            def fit_model(X,y,sample_weight,idx=""):
                    m = model_instance(model_type=self.model_type)
                    m.model = MLPClassifier((20,20,4),activation="relu")
                    m.model.fit(X,y)
                    m.__predict_fn__ = m.model.predict_proba
                    return m
        else:
            raise ValueError("Unsupported model type")

        logger.debug(f"Total samples: {len(y)}, Kept for training: {keep_mask.sum()}")

        # CV folds on the FULL dataset (same as run_model)
        kf = KFold(n_splits=self.n_splits,shuffle=True, random_state = config.RANDOM_SEED)
        k_orders = [i for i in kf.split(X,y)]

        if groups is not None:
            unique_groups = np.unique(groups)
            if len(unique_groups) < 5:
                gfk = KFold(n_splits=5, shuffle=True, random_state=config.RANDOM_SEED)
            else:
                gfk = GroupKFold(n_splits=5)
            k_orders = [i for i in gfk.split(X, y, groups=groups)]

        rev_order = np.argsort(np.concatenate([i[1] for i in k_orders]), kind='stable')

        self.models = []
        self.predictions = []
        model_idx = 0
        for train_idx, test_idx in tqdm.tqdm(k_orders):
            # Filter training portion: keep only samples in keep_mask, use relabeled y
            fold_keep = keep_mask[train_idx]
            filtered_train_idx = train_idx[fold_keep]
            X_train_fold = X.iloc[filtered_train_idx]
            y_train_fold = y_filtered[filtered_train_idx]
            sw = sample_weight[filtered_train_idx] if sample_weight is not None else None

            m = fit_model(X_train_fold, y_train_fold, sample_weight=sw, idx=model_idx)
            self.models.append(m)
            # Predict on FULL test split (unfiltered)
            self.predictions.append(m.predict(X.iloc[test_idx]))
            model_idx += 1

        return np.concatenate(self.predictions)[rev_order]


def target_decoy_qvalues(scores, is_decoy, target_decoy_ratio=1.0, rows=None):
    """JMod's target-decoy q-values, ranked by *scores* (highest first):
    (1 + decoys at or above) / (targets at or above) x *target_decoy_ratio*,
    monotonized, so each is the lowest at or below it.  Ties keep the order of
    the rows (a stable sort).  Every q-value JMod reports is this: Qvalue,
    Protein_Qvalue, Channel_Qvalue and the experiment's global q-values
    (multi_run.global_qvalues).

    With *rows* (a mask), of those rows alone, NaN for every other.
    """
    q = np.full(len(scores), np.nan)
    idx = np.arange(len(scores)) if rows is None else np.flatnonzero(rows)
    order = idx[np.argsort(-np.asarray(scores)[idx], kind="stable")]
    decoy = np.asarray(is_decoy, bool)[order]
    with np.errstate(divide="ignore"):   # no target yet at the very top: inf, monotonized away
        q_ordered = (1 + np.cumsum(decoy)) / np.cumsum(~decoy) * target_decoy_ratio
    q[order] = np.minimum.accumulate(q_ordered[::-1])[::-1]
    return q


def model_matrix(features, columns):
    """The model's input: *columns* of *features* as floats, less those with
    fewer than two values (all null, say, when the run has no ion mobility).
    Returns (the matrix, the columns dropped)."""
    X = features.select(columns).to_pandas().astype(float)
    dead = [c for c in X.columns if X[c].nunique(dropna=True) < 2]
    X = X.drop(columns=dead)
    infinite = X.columns[np.isinf(X.to_numpy()).any(axis=0)].tolist()
    if infinite:
        raise ValueError(f"Channel FDR: infinite values in {infinite}")
    return X, dead


def feature_importance(model):
    """Each feature's share of the model's gain: a table, one row per feature,
    highest first, of its mean (IMPORTANCE_COLUMN) and standard deviation
    (IMPORTANCE_SPREAD_COLUMN) over the CV folds' models."""
    rows = []
    for fold in model.models:
        if model.model_type == "xg":
            gain = fold.model.get_score(importance_type="gain")
            rows.append([gain.get(c, 0.0) for c in model.columns])
        else:
            rows.append(list(np.asarray(fold.model.feature_importances_, dtype=float)))
    table = pd.DataFrame(rows, columns=model.columns)
    table = table.div(table.sum(axis=1).replace(0, np.nan), axis=0)
    return (pd.DataFrame({IMPORTANCE_COLUMN: table.mean(), IMPORTANCE_SPREAD_COLUMN: table.std(ddof=0)})
            .rename_axis("feature").sort_values(IMPORTANCE_COLUMN, ascending=False))
