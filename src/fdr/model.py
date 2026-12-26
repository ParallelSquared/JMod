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

from src.config import constants
from src.fdr.report import IMPORTANCE_COLUMN, IMPORTANCE_SPREAD_COLUMN
from src.utils.logger import logger
from src.utils.errors import JModError


def estimate_pep(scores, is_decoy):
    """Estimate Posterior Error Probability via isotonic regression.

    Fits a non-decreasing decoy probability curve over the score distribution.
    PEP = decoy_prob / (1 - decoy_prob), clamped to [0, 1].  Rows with the
    same score are one point, weighted by their rows, so they get one PEP
    whatever the order of the rows.
    """
    scores = np.asarray(scores)
    is_decoy = np.asarray(is_decoy, bool)
    # the distinct scores, highest first: their decoy share and number of rows
    distinct, inverse, counts = np.unique(-scores, return_inverse=True, return_counts=True)
    decoy_share = np.bincount(inverse, weights=is_decoy, minlength=len(distinct)) / counts

    ir = IsotonicRegression(y_min=0, y_max=1, increasing=True)
    fitted = ir.fit_transform(np.arange(len(distinct)), decoy_share, sample_weight=counts)

    pep = fitted / (1 - fitted + 1e-10)
    pep = np.clip(pep, 0, 1)
    return pep[inverse]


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
# ahead of the first decoy): still scored, with a warning.  Every scoring
# checks it: the precursors', the plex sets' and the channel FDR's
MIN_DECOYS = 100

# The semi-supervised fit (fit_semi_supervised), the same for every scoring.
# After each fit, targets the model already calls decoy-like (PEP >= PEP_CUT)
# are relabelled as decoys, and the model is refitted on the decoys, those, and
# the confident targets (q <= TRAIN_Q)
N_ITERATIONS = 3
TRAIN_Q = 0.01          # a target this confident is a positive for the refit
PEP_CUT = 0.90          # a target this decoy-like is relabelled a decoy for it


class score_model():
    """A cross-validated classifier of *model_type* ("xg", "rf", "lda" or
    "nn").  *max_depth* and *rounds* are the XGBoost model's tree depth and
    boosting rounds; the random forest's depth is constants.tree_max_depth."""

    def __init__(self, model_type, max_depth=10, rounds=500, n_splits=CV_FOLDS):
        self.model_type = model_type
        self.max_depth = max_depth
        self.rounds = rounds
        self.n_splits = n_splits

    def _fit(self, X, y, sample_weight=None):
        """One model, fitted on (*X*, *y*)."""
        m = model_instance(model_type=self.model_type)
        if self.model_type == "rf":
            m.model = RandomForestClassifier(n_estimators=200, max_depth=constants.tree_max_depth, n_jobs=-1,
                                             random_state=constants.RANDOM_SEED)
            m.model.fit(X, y, sample_weight=sample_weight)
            m.__predict_fn__ = m.model.predict_proba
        elif self.model_type == "lda":
            m.model = LinearDiscriminantAnalysis()
            m.model.fit(X, y)
            m.__predict_fn__ = m.model.predict_proba
        elif self.model_type == "xg":
            param = {'objective': 'binary:logistic',
                     'eval_metric': 'aucpr',
                     'eta': 0.1,
                     'max_depth': self.max_depth,
                     'subsample': 0.8,
                     'colsample_bytree': 0.8,
                     'tree_method': 'hist',
                     'nthread': -1,
                     'seed': constants.RANDOM_SEED,
                     'min_child_weight': .5}
            dtrain = xgb.DMatrix(X, y, weight=sample_weight, feature_names=list(X.columns))
            m.model = xgb.train(param, dtrain=dtrain, num_boost_round=self.rounds)
            # TODO: predict the log-odds (output_margin=True) instead of the
            # probability: in float32 every log-odds above ~17 is exactly 1.0,
            # so the best IDs (and the protein groups scored by them) tie.
            # Needs a full entrapment validation
            m.__predict_fn__ = lambda X: m.model.predict(xgb.DMatrix(X, feature_names=list(X.columns)))
        else:   # "nn"
            m.model = MLPClassifier((20, 20, 4), activation="relu")
            m.model.fit(X, y)
            m.__predict_fn__ = m.model.predict_proba
        return m

    def run_model(self, X, y, groups=None, train_mask=None, sample_weight=None):
        """Out-of-fold predictions for every row of *X*, one model per fold
        (kept in .models).  With *groups*, a group's rows are all in one fold.
        With *train_mask*, only its rows are trained on; the others are still
        predicted, by the fold that holds them out."""
        if self.model_type not in ("rf", "lda", "xg", "nn"):
            raise JModError("Unsupported model type")
        if self.model_type == "nn":
            X = pd.DataFrame(preprocessing.StandardScaler().fit(X).transform(X), columns=X.columns)

        trained = np.ones(len(y), bool) if train_mask is None else np.asarray(train_mask, bool)
        n_positive = int(np.asarray(y)[trained].sum())
        logger.info(f"Total samples: {int(trained.sum())}, Positive: {n_positive}, "
                    f"Negative: {int(trained.sum()) - n_positive}")

        if groups is None:
            folds = KFold(n_splits=self.n_splits, shuffle=True, random_state=constants.RANDOM_SEED)
        elif len(np.unique(groups)) < 5:
            logger.warning(f"Warning: Only {len(np.unique(groups))} unique groups for 5-fold CV. Using KFold instead.")
            folds = KFold(n_splits=5, shuffle=True, random_state=constants.RANDOM_SEED)
        else:
            folds = GroupKFold(n_splits=5)
        k_orders = list(folds.split(X, y, groups=groups))
        rev_order = np.argsort(np.concatenate([test for _, test in k_orders]), kind='stable')

        self.models = []
        self.predictions = []
        for train_idx, test_idx in tqdm.tqdm(k_orders):
            train_idx = train_idx[trained[train_idx]]
            weights = sample_weight[train_idx] if sample_weight is not None else None
            m = self._fit(X.iloc[train_idx], y[train_idx], sample_weight=weights)
            self.models.append(m)
            self.predictions.append(m.predict(X.iloc[test_idx]))
        return np.concatenate(self.predictions)[rev_order]


def target_decoy_qvalues(scores, is_decoy, target_decoy_ratio=1.0, rows=None):
    """JMod's target-decoy q-values, ranked by *scores* (highest first):
    (1 + decoys at or above) / (targets at or above) x *target_decoy_ratio*,
    monotonized, so each is the lowest at or below it.  Rows with the same
    score are one step: each counts every target and decoy at its score, so a
    q-value does not depend on the order of the rows.  Every q-value JMod
    reports is this: Qvalue,
    Protein_Qvalue, Channel_Qvalue and the experiment's global q-values
    (multi_run.global_qvalues).

    With *rows* (a mask), of those rows alone, NaN for every other.
    """
    q = np.full(len(scores), np.nan)
    idx = np.arange(len(scores)) if rows is None else np.flatnonzero(rows)
    order = idx[np.argsort(-np.asarray(scores)[idx], kind="stable")]
    ranked = np.asarray(scores)[order]
    decoy = np.asarray(is_decoy, bool)[order]
    # the counts at the last row of each run of equal scores, for every row of it
    last = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    at = last[np.searchsorted(last, np.arange(len(order)))]
    with np.errstate(divide="ignore"):   # no target yet at the very top: inf, monotonized away
        q_ordered = (1 + np.cumsum(decoy)[at]) / np.cumsum(~decoy)[at] * target_decoy_ratio
    q[order] = np.minimum.accumulate(q_ordered[::-1])[::-1]
    return q


def fit_semi_supervised(X, is_decoy, groups, model_type, max_depth, rounds, refit_rounds=None,
                        target_decoy_ratio=1.0, train_mask=None, qvalues=None, pep=None,
                        name="Scoring", unit="target"):
    """The semi-supervised fit every scoring uses: N_ITERATIONS fits of
    score_model on *X*, the targets (~*is_decoy*) the positives, each fit's
    predictions out of fold, a group (*groups*) never split between training
    and test.

    The first fit trains on every row of *train_mask* (default: every row).
    Each refit trains on the decoys, the confident targets (q <= TRAIN_Q) and
    the targets the last fit calls decoy-like (PEP >= PEP_CUT), those relabelled
    decoys, all within *train_mask*.  Every row is still scored.

    *max_depth* is the XGBoost trees' depth, *rounds* the first fit's boosting
    rounds and *refit_rounds* each refit's (default: *rounds*).  *qvalues* and
    *pep* take a score and return the q-values and PEP the refits are picked
    by; by default target_decoy_qvalues (with *target_decoy_ratio*) and
    estimate_pep over the *train_mask* rows, NaN for the rest.

    Columns of *X* with no information on this run are left out first
    (informative_features); with none left there is nothing to fit, and None
    is returned, with a warning.

    A refit needs both classes.  It has none of its positives when no target
    reached TRAIN_Q in the last fit, and none of its negatives with no decoy
    (only the precursor scoring is run without any).  Then the last fit's scores
    are kept, with a warning naming *name* and *unit* (what a target is).

    Returns (score, q-values, the last fit's feature importance: None for the
    "lda" and "nn" models), or None.
    """
    X = informative_features(X, name)
    if X.shape[1] == 0:
        logger.warning(f"{name}: no feature varies on this run. Nothing is scored")
        return None
    is_decoy = np.asarray(is_decoy, bool)
    trainable = np.ones(len(is_decoy), bool) if train_mask is None else np.asarray(train_mask, bool)
    if qvalues is None:
        def qvalues(score):
            return target_decoy_qvalues(score, is_decoy, target_decoy_ratio, trainable)
    if pep is None:
        def pep(score):
            values = np.full(len(score), np.nan)
            values[trainable] = estimate_pep(score[trainable], is_decoy[trainable])
            return values
    refit_rounds = rounds if refit_rounds is None else refit_rounds
    y = (~is_decoy).astype(int)

    logger.info(f"  scoring iteration 1/{N_ITERATIONS}")
    model = score_model(model_type, max_depth=max_depth, rounds=rounds)
    score = model.run_model(X, y, groups=groups, train_mask=train_mask)
    q = qvalues(score)
    for iteration in range(2, N_ITERATIONS + 1):
        logger.info(f"  scoring iteration {iteration}/{N_ITERATIONS}")
        mined = ~is_decoy & (pep(score) >= PEP_CUT)
        keep = trainable & (is_decoy | (q <= TRAIN_Q) | mined)
        y_refit = np.where(mined, 0, y)
        n_positive = int(y_refit[keep].sum())
        if n_positive == 0 or n_positive == keep.sum():
            # The decoys are always kept, so with any there is a negative
            if not (is_decoy & trainable).any():
                problem = "there are no decoys to train on"
            else:
                problem = (f"no {unit} reached q <= {TRAIN_Q:g} in iteration {iteration - 1}, so it has no "
                           f"targets to train on: the model does not tell targets from decoys on this run")
            logger.warning(f"{name}: iteration {iteration} cannot be fitted: {problem}. "
                           f"Keeping iteration {iteration - 1}'s scores")
            break
        logger.info(f"    Kept {int(keep.sum())}/{keep.size} {unit}s and decoys, relabeled {int(mined.sum())} as decoys")
        model = score_model(model_type, max_depth=max_depth, rounds=refit_rounds)
        score = model.run_model(X, y_refit, groups=groups, train_mask=keep)
        q = qvalues(score)
    model.columns = list(X.columns)
    importance = feature_importance(model) if model_type in ("xg", "rf") else None
    return score, q, importance


def model_matrix(features, columns):
    """The model's input: *columns* of *features* (polars) as floats.  An
    infinite value is an error, except in a column with no information,
    which the fit leaves out anyway (informative_features)."""
    X = features.select(columns).to_pandas().astype(float)
    infinite = [c for c in X.columns if np.isinf(X[c]).any() and X[c].nunique(dropna=True) > 1]
    if infinite:
        raise ValueError(f"Infinite values in the model's features: {infinite}")
    return X


def informative_features(X, name):
    """*X* less its columns with fewer than two distinct values (all null, say,
    or all 0 on a run with no ion mobility), which no model can learn from:
    left out of every fit (fit_semi_supervised), and logged by *name*."""
    dead = [c for c in X.columns if X[c].nunique(dropna=True) < 2]
    left_out = (f" ({len(dead)} left out, no information on this run: {', '.join(map(str, dead))})"
                if dead else "")
    logger.info(f"{name}: {X.shape[1] - len(dead)} features{left_out}")
    return X.drop(columns=dead)


def feature_importance(model):
    """Each feature's share of the CV folds' models' total gain (the gain summed
    over the splits on it): a table, one row per feature, highest first, of its
    mean (IMPORTANCE_COLUMN) and standard deviation (IMPORTANCE_SPREAD_COLUMN)
    over the folds.  The total gain, not the mean gain per split, which puts a
    feature split on once, near the root, above those the model leans on far
    more.  A random forest's is its impurity decrease (sklearn's
    feature_importances_), also a total over the splits."""
    rows = []
    for fold in model.models:
        if model.model_type == "xg":
            total = fold.model.get_score(importance_type="total_gain")
            rows.append([total.get(c, 0.0) for c in model.columns])
        else:
            rows.append(list(np.asarray(fold.model.feature_importances_, dtype=float)))
    table = pd.DataFrame(rows, columns=model.columns)
    table = table.div(table.sum(axis=1).replace(0, np.nan), axis=0)
    return (pd.DataFrame({IMPORTANCE_COLUMN: table.mean(), IMPORTANCE_SPREAD_COLUMN: table.std(ddof=0)})
            .rename_axis("feature").sort_values(IMPORTANCE_COLUMN, ascending=False))
