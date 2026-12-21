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

from src import config
from src.fdr.model import CV_FOLDS, MIN_DECOYS, fit_semi_supervised
from src.utils.logger import logger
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
              "unique_obs_int", 'MS1_Int',"MS1_Area", "iso_cor", "spectrum_cosine", "traceproduct","iso1_cor","iso2_cor","ms1_cor","plexfitMS1","plexfitMS1_p","plex_Area", "untag_prec","channel","time_channel",
              "silac_channel",
              "unique_frag_mz",
              "unique_obs_int",
              "file_name",
              "protein",
              "is_decoy_channel",
              "last_aa", "seq_len"]

# The library's RT and IM, as (observed, error, library): the observed value
# less its error.  The model is given where the library puts a precursor, not
# where it was seen (that is in the error), as only the first says anything
# about the peptide
LIBRARY_VALUES = [("rt", "rt_error", "predicted_rt"), ("prec_im", "im_error", "predicted_im")]


def library_values(columns):
    """The LIBRARY_VALUES whose observed value and error are both in *columns*."""
    return [v for v in LIBRARY_VALUES if v[0] in columns and v[1] in columns]


# The model's XGBoost: deeper than the plex-set scoring's and the channel
# FDR's, 500 boosting rounds in every fit
XGB_MAX_DEPTH = 10
XGB_ROUNDS = 500


def score_precursors(fdc, target_decoy_ratio, model_type="rf", fdr_t=None, folder=None):
    """
    Parameters
    ----------
    fdc : pandas.DataFrame
        All PSMs identified.
    model_type : string [autogluon]
                 Type of ML model used to discriminate targets and decoys.
                 Only 'autogluon' is supported in this implementation.
    fdr_t : float, optional
        The FDR threshold for the scoring report; by default the run's, --fdr.
    folder : str, optional
        The run's results folder: the scoring report goes into its scoring/
        (report.write_scoring_report), as the plex-set scoring's does.

    Returns
    -------
    fdc : pandas.DataFrame
        Updated dataframe with prediction values and Q-values.

    For a run of one channel, which never has a decoy channel (that takes two
    or more real ones: mass_tags.resolve_decoy_channel), so every row is
    trained on and counted.
    """
    if fdr_t is None:
        fdr_t = config.args.fdr

    assert model_type in ["lda", "rf", "xg"], 'model_type must be one of ["lda", "rf", "xg"]'

    logger.info("Scoring IDs")


    is_decoy = fdc["is_decoy"].to_numpy(bool)
    # As the channel FDR and the plex-set scoring check theirs, except that
    # everything downstream needs a Qvalue: too few rows to cross-validate is an
    # error, and without decoys (or targets) it is still scored, with a warning
    n_decoys, n_targets = int(is_decoy.sum()), int((~is_decoy).sum())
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

    # The library's RT and IM in place of the observed ones
    library = library_values(X.columns)
    for observed, error, value in library:
        X[value] = X[observed] - X[error]
    X = X.drop(columns=[c for c in {"rt", *(observed for observed, _, _ in library)} if c in X.columns])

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

    fitted = fit_semi_supervised(X, is_decoy, fdc.stripped_seq, model_type, XGB_MAX_DEPTH, XGB_ROUNDS,
                                 target_decoy_ratio=target_decoy_ratio,
                                 name="Precursor scoring", unit="target precursor")
    if fitted is None:   # everything downstream needs a Qvalue
        raise JModError("Precursor scoring: no feature varies on this run. Nothing to score with")
    output, qvalues, importance = fitted
    fdc["PredVal"] = output
    fdc["Qvalue"] = qvalues

    if folder:
        # The report of the last iteration's model, as the plex-set scoring's
        from src.fdr.report import FOLDER, write_scoring_report
        table = pl.from_pandas(X.rename(columns=str).reset_index(drop=True)).with_columns(
            pl.Series("is_decoy", is_decoy), pl.Series("PredVal", output), pl.Series("Qvalue", qvalues))
        write_scoring_report(table, importance, os.path.join(folder, FOLDER), fdr_t, unit="precursor")

    return fdc
