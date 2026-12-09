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

"""Label-free scoring: each precursor scored on its own, from its row's
features (score_precursors), with the shared model (model)."""

import os

import numpy as np
import polars as pl

from src.fdr.model import CV_FOLDS, MIN_DECOYS, estimate_pep, feature_importance, score_model, target_decoy_qvalues
from src.logger import logger
from src.utils.errors import JModError


# The columns of the run's IDs that the precursor scoring (score_precursors)
# never trains on: identity, list columns, MS1 quant's outputs and labels.  Also
# read by the plex-set scoring (fdr_plexset), so both models see the same
# per-channel evidence
NOT_FEATURES = ['spec_id', 'Ms1_spec_id', 'seq', 'window_mz', 'frag_names', 'frag_errors', 'frag_mz', 'frag_int', 'obs_int', 'stripped_seq',
              'untag_seq', 'is_decoy', 'all_ms1_specs', 'all_ms1_iso0vals', 'all_ms1_iso1vals', 'all_ms1_iso2vals','all_ms1_iso3vals', 'all_ms1_iso4vals',
              'all_ms1_iso5vals','all_ms1_iso6vals','all_ms1_iso7vals',"plexfittrace","plexfit_ps","untag_prec","plexfittrace_spec_all","plexfittrace_all",
              "plexfittrace_ps_all",
              "unique_frag_mz", "untag_prec",
              "channels_matched",
              "unique_obs_int", 'MS1_Int',"MS1_Area", "iso_cor", "cosine", "traceproduct","iso1_cor","iso2_cor","ms1_cor","plexfitMS1","plexfitMS1_p","plex_Area", "untag_prec","channel","time_channel",
              "silac_channel",
              "unique_frag_mz",
              "unique_obs_int",
              "file_name",
              "protein",
              "is_decoy_channel"]


def score_precursors(fdc, target_decoy_ratio, model_type="rf",fdr_t=0.01, folder=None):
    """
    Parameters
    ----------
    fdc : pandas.DataFrame
        All PSMs identified.
    model_type : string [autogluon]
                 Type of ML model used to discriminate targets and decoys.
                 Only 'autogluon' is supported in this implementation.
    fdr_t : float
        False discovery rate threshold.
    folder : str, optional
        The run's results folder: the scoring report goes into its scoring/
        (report.write_scoring_report), as the plex-set scoring's does.

    Returns
    -------
    fdc : pandas.DataFrame
        Updated dataframe with prediction values and Q-values.

    The decoy channel's rows (is_decoy_channel: the tag channel left empty in
    the sample, its targets and its library decoys) are scored -- the channel
    FDR needs their PredVal -- but never trained on nor counted: a channel with
    nothing in it is no target, and its library decoys have no targets to
    stand for.  Their Qvalue is NaN.
    """

    assert model_type in ["lda", "rf", "xg"], 'model_type must be one of ["lda", "rf", "xg"]'

    logger.info("Scoring IDs")


    ## Only decoys are negatives - all targets are positives
    y = np.array(~fdc["is_decoy"], dtype=int)
    is_decoy = fdc["is_decoy"].to_numpy(bool)
    real = (~fdc["is_decoy_channel"].to_numpy(bool) if "is_decoy_channel" in fdc.columns
            else np.ones(len(fdc), bool))
    # As the channel FDR and the plex-set scoring check theirs, except that
    # everything downstream needs a Qvalue: too few rows to cross-validate is an
    # error, and without decoys (or targets) it is still scored, with a warning
    n_decoys, n_targets = int((is_decoy & real).sum()), int((~is_decoy & real).sum())
    if n_decoys + n_targets < CV_FOLDS:
        raise JModError(f"Precursor scoring: only {n_decoys + n_targets} precursors. Too few to score")
    if n_decoys == 0 or n_targets == 0:
        logger.warning(f"Precursor scoring: no {'decoy' if n_decoys == 0 else 'target'} precursors; "
                       f"Qvalue is not an FDR estimate")
    elif n_decoys < MIN_DECOYS:
        logger.warning(f"Precursor scoring: only {n_decoys} decoy precursors; Qvalue is coarse")

    X = fdc.drop([c for c in NOT_FEATURES if c in fdc.columns], axis=1)
    # Internal bookkeeping columns are never features. __fdc_idx in particular is
    # a row index whose ordering encodes the label -- each spectrum writes its
    # targets before its decoys -- so leaving it in lets the model read the answer
    # off the index and inflates the apparent separation. Dropped by prefix rather
    # than by name so future internal columns cannot leak the same way.
    X = X.drop(columns=[c for c in X.columns if str(c).startswith("__")])

    # Compute predicted RT (library RT) from observed RT minus RT error
    if 'rt' in X.columns and 'rt_error' in X.columns:
        X['predicted_rt'] = X['rt'] - X['rt_error']
    X = X.drop(columns=[c for c in ['rt'] if c in X.columns])

    # Quantile-bin positional/intensity features into 100 bins
    QBIN_FEATURES = ['predicted_rt', 'mz', 'coeff', 'tic']
    for col in QBIN_FEATURES:
        if col in X.columns:
            vals = X[col].values.astype(float)
            valid = vals[~np.isnan(vals)]
            if len(valid) > 0:
                edges = np.quantile(valid, np.linspace(0, 1, 101))
                binned = np.searchsorted(edges, vals, side='right').astype(float)
                binned = np.clip(binned, 1, 100)
                X[col + '_qbin'] = binned
            X = X.drop(columns=[col])

    X[np.isnan(X)]=0 ## set nans to zero (mostly for r2 values)

    # Iterative training: 3 iterations with target filtering and negative mining
    n_iterations = 3
    pred = None
    fdc_qvalues = None

    for itr in range(n_iterations):
        logger.info(f"  scoring iteration {itr + 1}/{n_iterations}")

        if itr == 0:
            sc_model = score_model(model_type)
            pred = sc_model.run_model(X, y, groups=fdc.stripped_seq, train_mask=real)
        else:
            pep_values = np.full(len(pred), np.nan)
            pep_values[real] = estimate_pep(pred[real], is_decoy[real])

            y_filtered = y.copy()
            neg_mine_mask = (y_filtered == 1) & (pep_values >= 0.90)
            y_filtered[neg_mine_mask] = 0

            keep_mask = real & (is_decoy | (fdc_qvalues <= 0.01) | neg_mine_mask)

            n_kept = keep_mask.sum()
            n_relabeled = neg_mine_mask[keep_mask].sum()
            logger.info(f"    Kept {n_kept}/{len(keep_mask)} samples, relabeled {n_relabeled} as decoys")

            sc_model = score_model(model_type)
            pred = sc_model.run_model_filtered(X, y, keep_mask, y_filtered, groups=fdc.stripped_seq)

        # Compute q-values for this iteration
        fdc_qvalues = target_decoy_qvalues(pred, is_decoy, target_decoy_ratio, real)

    if len(pred.shape)==2:
        output = pred[:,1]
    else:
        output = pred

    qvalues = target_decoy_qvalues(output, is_decoy, target_decoy_ratio, real)
    fdc["PredVal"] = output
    fdc["Qvalue"] = qvalues

    if folder:
        # The report of the last iteration's model, as the plex-set scoring's:
        # over the rows it scores and counts (not the decoy channel)
        from src.fdr.report import FOLDER, write_scoring_report
        importance = None
        if model_type in ("xg", "rf"):
            sc_model.columns = list(X.columns)
            importance = feature_importance(sc_model)
        table = pl.from_pandas(X[real].rename(columns=str).reset_index(drop=True)).with_columns(
            pl.Series("is_decoy", is_decoy[real]), pl.Series("PredVal", output[real]),
            pl.Series("Qvalue", qvalues[real]))
        write_scoring_report(table, importance, os.path.join(folder, FOLDER), fdr_t, unit="precursor")

    return fdc
