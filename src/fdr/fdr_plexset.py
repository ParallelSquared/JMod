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

"""Plex-set scoring: the scoring of a run with 2 or more channels, one row per
plex set, giving each set's PredVal and Qvalue (fdr.score_run.score_ids;
label-free runs are scored per precursor, score_precursors).

A plex set is one untagged precursor in one run: the same peptide searched once
per channel, targets and decoys apart (each channel's target has its own decoy,
and the decoys of a set share their untagged precursor, as the targets do).
The model sees every channel of the set at once: the measurements of each
channel side by side, and whether the channels agree with each other -- real
channels of one peptide co-elute and share their errors; the channels of a
false set are independent draws and need not.

It is built from the same per-channel measurements the precursor scoring
trains on (fdr_precursor.NOT_FEATURES says which are not), and from no score
or q-value (FIRST_MODEL_OUTPUTS).  Nothing from MS1 quant either: it
quantifies targets alone, so anything it computes would tell the targets from
the decoys.  The decoy channel's rows are left out of every feature: a set
seen only in the decoy channel has no PredVal or Qvalue.  On a 5-plex
entrapment run (422k sets) features comparing the decoy channel with the real
ones changed nothing, and taking it into the summaries cost 1.7% of the sets at
1% entrapment FDP.

Fitted as the precursor scoring is: cross-validated, grouped by peptide, with
two semi-supervised refits on this model's own q-values.  The q-values use the
run's target/decoy ratio, as the precursor scoring's do.
"""

import os
import warnings

import numpy as np
import pandas as pd
import polars as pl

from src import config
from src.utils.logger import logger

# Into the run's scoring folder (report.FOLDER), beside the report
FEATURE_FILE = "plex_set_features.parquet"
SCORE_COLUMNS = ["PredVal", "Qvalue"]

# What a plex set is: one peptide and charge in one run, target or decoy, and
# on timeplex one time channel (the time channels are separate injections).
# time_channel is in the rows only on timeplex: set_keys
SET_KEYS = ["file_name", "untag_prec", "is_decoy", "time_channel"]
# Carried into the feature table so it stands on its own; not features
_ID_COLUMNS = [*SET_KEYS, "stripped_seq"]
# The CV groups: a peptide's charges in one fold, as for the precursor scoring
GROUP_COLUMN = "stripped_seq"


def set_keys(columns):
    """The SET_KEYS in *columns*, which group a table's rows into plex sets."""
    return [c for c in SET_KEYS if c in columns]

# The scores and q-values, and what is built on them, never features here
# (all are made after this model runs; listed so they never can be)
FIRST_MODEL_OUTPUTS = ["PredVal", "Qvalue", "Protein_Qvalue", "ChannelScore",
                       "Channel_Qvalue", "Protein_Channel_Qvalue"]
# The channels of a set are laid side by side in this order, highest first:
# <feature>_rank<i> is the i-th channel's.  By rank, not by channel: the model
# is to learn how many channels agree and how well, not anything about a
# particular channel (its mass offset, how often it is empty), which would also
# not carry over from one plex to another.  A raw match score, not PredVal; ties
# keep the row order.  As many ranks as the run's largest set has channels, up
# to MAX_RANKS; a set with fewer has null in the rest
RANK_BY = "hyperscore"
MAX_RANKS = 16
# Where each channel eluted, and its m/z error: real channels of one peptide
# agree, the channels of a false set need not.  Their range over the set
# (<feature>_range), and each channel's distance from the first-ranked one
# (<feature>_from_best_rank<i>)
AGREEMENT = ["rt", "prec_im", "mz_error"]
# Library values, the same in every channel of a set (mz moves only by the
# tag's mass): one column each, their median over the set, under their own name
# rather than as SUMMARIES.  predicted_rt and predicted_im, the library's RT
# and IM, are the observed values less their errors (channel_frame); the
# observed ones are in AGREEMENT
SET_CONSTANTS = ["z", "pep_len", "mz", "predicted_rt", "predicted_im"]
# Each measurement summarised over the set's channels (<feature>_<summary>):
# any of mean, median, min, max, std.  RANK_ARRAYS adds each measurement
# channel by channel, by rank (<feature>_rank<i>).  On a 5-plex run (25k sets)
# the summaries alone gave the most sets at 1% FDR: 2,126, against 2,105 with
# the rank arrays too and 1,950 with the rank arrays alone -- a tree splits on
# one column at a time, so it cannot take the minimum over the rank columns
# itself, and hundreds of sparse rank columns give it more noise to fit.  No
# mean: with a set's channels agreeing it is the median, and with one near
# empty the median is the steadier of the two; the channels' agreement is in
# min and max (and the elution and fragment comparisons), not a second centre
SUMMARIES = ["median", "min", "max"]
# Which end of each measurement is the better match, by its definition (not
# measured on a run): "max" for similarities, correlations, counts, matched
# fractions and scores; "min" for residuals, distances, error sizes, angles
# and roughness; None where neither end is (a signed error, or a property of
# the spectrum or peptide rather than of the match).  Of min and max, a
# measurement keeps only its better end, and with None neither: the set's best
# channel and its centre, not its worst.  On a 5-plex entrapment run (422k
# sets) that found as many original peptides at 1% entrapment FDP as all of
# median, min and max (paired 50,464 against 50,295, combined 48,941 against
# 48,990) with 211 features rather than 291, and on a 9-plex nPOP run (56k
# sets) 6,971 sets at 1% FDR against 6,861; the worse ends had held under 2% of
# the model's gain.  A measurement not here keeps all of SUMMARIES.  Its own
# list, apart from the channel FDR's (fdr_channel._FROM_EXTREME)
_CORRELATIONS = ["mean_frag_corr", "median_frag_corr", "max_frag_corr", "min_frag_corr",
                 "mean_top3_frag_corr", "frac_corr_above_0p5", "mean_frag_mean_corr",
                 *[f"top{i}_{kind}" for kind in ("frag_mean_corr", "frag_sum_corr", "pair_corr")
                   for i in range(1, 11)]]
BETTER_END = {
    **dict.fromkeys(["hyperscore", "coeff", "apex_pc1", "num_lib", "b_counts", "y_counts", "longest_y_ions",
                     "n_scans", "n_corr_frags", "frac_lib_int", "frac_dia_int", "frac_int_matched",
                     "frac_int_matched_pred", "frac_int_matched_pred_sigcoeff", "frac_int_pred",
                     "frac_int_uniq", "frac_int_uniq_pred", "spec_r2", "prec_r2", "prec_r2_uniq",
                     # -log2 of the normalized distance: higher is the closer fit
                     "manhattan_distances", "manhattan_distances_nearby_max",
                     "fitted_spectral_contrasts",
                     *_CORRELATIONS, *[f"im_{c}" for c in _CORRELATIONS],
                     "mean_prec_frag_corr", "max_prec_frag_corr", "im_prec_frag_mean", "im_prec_frag_max",
                     "cons_sum_frag_corr", "gau_sum_frag_corr"], "max"),
    **dict.fromkeys(["scribe_scores", "scribe_scores_nearby_min", "gof_stats", "gof_stats_nearby_min",
                     "max_matched_residuals", "max_matched_residuals_nearby_min", "max_unmatched_residuals",
                     "med_frag_error", "mz_error", "sq_mz_error", "sq_rt_error", "ent_norm_angle",
                     "resp_ent_norm_angle",
                     # the squared second derivative of the elution: lower is smoother
                     "smoothness"], "min"),
    **dict.fromkeys(["rt_error", "im_error",                  # signed
                     "tic",                                   # the spectrum's
                     "frac_shared_intensity",                 # the peptide's fragments shared across channels
                     "std_frag_corr", "im_std_frag_corr",     # a spread
                     "n_corr_scans"], None),                  # the correlation window's size
}
RANK_ARRAYS = False
# Cross-channel elution (elution_features): each channel's MS2 coefficient
# trace over the DIA cycles, from the search's per-scan coefficients.  Real
# channels of one peptide co-elute, so their traces rise and fall together;
# the channels of a false set are independent draws.  A correlation needs at
# least this many cycles in the set's traces, and two traces that vary
ELUTION_MIN_CYCLES = 3
# Summaries over the set's channels, or pairs of them, of the elution and
# fragment comparisons (no mean, as SUMMARIES)
ELUTION_SUMMARIES = ["median", "min", "max"]
# Cross-channel fragments (fragment_features): a correlation between two
# channels' channel-specific fragment intensities needs this many fragments
# both matched
FRAGMENT_MIN_COMMON = 3

# The model's XGBoost, shallower than the precursor scoring's (depth 10).  At
# 500 rounds, depths 6, 8 and 10 gave the same IDs at matched entrapment FDP on
# a 9-plex nPOP run (56k sets), within +-1.5%: the shallower trees, which
# overfit a small run less
XGB_MAX_DEPTH = 6
XGB_ROUNDS = 500
# Models that take a missing value as it is; a set of one channel has no spread
_NAN_MODELS = ("xg", "rf")


def channel_columns(rows):
    """The per-channel measurements of *rows* the model is built from: the
    precursor scoring's inputs (every numeric column but fdr_precursor.NOT_FEATURES
    and the internal "__" ones), with its predicted_rt and predicted_im in place
    of rt and prec_im, and none of FIRST_MODEL_OUTPUTS.  Nor the set medians
    (median_<m>, and diff_<m>_from_median: a channel's distance from it), which
    are the same in every channel of a set: the model's own summaries of <m>
    already hold them."""
    from src.fdr.fdr_channel import _FROM_SET_MEDIANS, _SET_MEDIANS
    from src.fdr.fdr_precursor import NOT_FEATURES, library_values
    excluded = (set(NOT_FEATURES) | set(FIRST_MODEL_OUTPUTS) | set(_SET_MEDIANS) | set(_FROM_SET_MEDIANS)
                | {"rt"} | {observed for observed, _, _ in library_values(rows.columns)})
    columns = [c for c in rows.columns
               if c not in excluded and not str(c).startswith("__")
               and pd.api.types.is_numeric_dtype(rows[c]) and not pd.api.types.is_bool_dtype(rows[c])]
    return columns + [library for _, _, library in library_values(rows.columns)]


def placeholder_rules(columns):
    """{column: the rows where its value is one of JMod's placeholders} for the
    columns in *columns*: the channel FDR's rules (fdr_channel._PLACEHOLDERS,
    each checked against a real run), plus sq_mz_error, the square of
    mz_error's -1.  Only the rules whose column, and every column the rule
    reads, are in *columns*."""
    from src.fdr.fdr_channel import _PLACEHOLDERS
    rules = {**_PLACEHOLDERS, "sq_mz_error": pl.col("mz_error") == -1}
    return {c: mask for c, mask in rules.items()
            if c in columns and set(mask.meta.root_names()) <= set(columns)}


def summaries_of(measurement):
    """The SUMMARIES *measurement* is summarised by over a set: of min and max,
    only its BETTER_END, and neither where it has none; all of them for a
    measurement not in BETTER_END."""
    if measurement not in BETTER_END:
        return SUMMARIES
    better = BETTER_END[measurement]
    return [s for s in SUMMARIES if s not in ("min", "max") or s == better]


def set_features(rows, scan_coeffs=None, scan_cycles=None, list_cols=None, label_name=None):
    """One row per plex set of *rows* (pandas, one row per precursor-channel),
    sorted by "__set" (the set's number, from its set_keys): its
    _ID_COLUMNS, n_channels, n_channels_ms1 (those with an MS1 peak: an
    mz_error), for every channel_columns measurement its summaries_of over the set
    and (RANK_ARRAYS) its value in each channel by rank (RANK_BY), but the
    SET_CONSTANTS, once each, and the AGREEMENT features.  With *scan_coeffs* (the
    search's per-scan coefficients) and *scan_cycles* (fdr_channel.ms2_cycles'
    table), the elution_features; with *list_cols* (the apex scans' matched
    fragments, by __fdc_idx) and *label_name* (the mass tag or SILAC label on
    the sequences), the fragment_features.

    The decoy channel's rows are left out (a set seen only in it has no
    row)."""
    group = rows.groupby(set_keys(rows.columns), sort=False).ngroup().to_numpy()
    real = (~rows["is_decoy_channel"].to_numpy(bool) if "is_decoy_channel" in rows.columns
            else np.ones(len(rows), bool))
    from src.fdr.fdr_precursor import library_values
    measured = channel_columns(rows)
    constants = [c for c in SET_CONSTANTS if c in measured]
    summarised = [c for c in measured if c not in constants]
    library = library_values(rows.columns)
    agreement = [c for c in AGREEMENT if c in rows.columns and rows.loc[real, c].nunique() > 1]
    rule_columns = [c for mask in placeholder_rules(rows.columns).values() for c in mask.meta.root_names()]
    read = [c for c in dict.fromkeys([*_ID_COLUMNS, *measured, *agreement, *[c for v in library for c in v[:2]],
                                      *rule_columns,
                                      "seq", "z", "time_channel", "spec_id", "__fdc_idx"])
            if c in rows.columns]

    def channel_frame(which):
        frame = pl.from_pandas(rows.loc[which, read].reset_index(drop=True)).with_columns(
            pl.Series("__set", group[which]))
        # A placeholder (mz_error's -1 for no MS1 peak, say) is not a
        # measurement: null, so the means, ranges and distances between
        # channels skip it, rather than read it as a real value.  All
        # evaluated on the values as written
        frame = frame.with_columns(pl.when(mask).then(None).otherwise(pl.col(c)).alias(c)
                                   for c, mask in placeholder_rules(frame.columns).items())
        frame = frame.with_columns((pl.col(observed) - pl.col(error)).alias(value)
                                   for observed, error, value in library)
        return frame.with_columns(_rank=pl.col(RANK_BY).fill_null(-np.inf).fill_nan(-np.inf)
                                  .rank("ordinal", descending=True).over("__set"))

    df = channel_frame(real).filter(pl.col("_rank") <= MAX_RANKS)
    n_ranks = int(df["_rank"].max() or 0)

    first = pl.col("_rank") == 1
    # each channel's distance from the first-ranked one, for AGREEMENT
    df = df.with_columns((pl.col(c) - pl.col(c).filter(first).first().over("__set")).abs().alias(f"{c}_from_best")
                         for c in agreement)
    many = pl.len() > 1
    others = ~first
    features = df.group_by("__set").agg(
        *[pl.col(c).first() for c in _ID_COLUMNS if c in df.columns],
        pl.len().alias("n_channels"),
        *([pl.col("mz_error").is_not_null().sum().alias("n_channels_ms1")] if "mz_error" in df.columns else []),
        *[pl.col(c).median() for c in constants],
        *[getattr(pl.col(c), stat)().alias(f"{c}_{stat}") for stat in SUMMARIES for c in summarised
          if stat in summaries_of(c)],
        *[pl.when(many).then(pl.col(c).max() - pl.col(c).min()).alias(f"{c}_range") for c in agreement],
        *[getattr(pl.col(f"{c}_from_best").filter(others), stat)().alias(f"{c}_from_best_{stat}")
          for stat in SUMMARIES for c in agreement],
    )
    if scan_coeffs is not None:
        features = features.join(elution_features(df, scan_coeffs, scan_cycles, n_ranks),
                                 on="__set", how="left")
    if list_cols is not None and label_name is not None:
        features = features.join(fragment_features(df, list_cols, label_name, n_ranks),
                                 on="__set", how="left")
    if RANK_ARRAYS:
        # each measurement channel by channel, side by side
        values = [*summarised, *[f"{c}_from_best" for c in agreement]]
        wide = df.pivot(on="_rank", index="__set", values=values, sort_columns=True)
        wide = wide.rename({(f"{v}_{i}" if len(values) > 1 else str(i)): f"{v}_rank{i}"
                            for v in values for i in range(1, n_ranks + 1)})
        # the first-ranked channel's distance from itself is 0 by definition
        wide = wide.drop([f"{c}_from_best_rank1" for c in agreement])
        features = features.join(wide, on="__set", how="left")
    return features.sort("__set")


def channel_traces(ranked, scan_coeffs, scan_cycles):
    """Each channel's MS2 coefficient trace: (__set, _rank, cycle, coeff), one
    row per cycle in which it has a coefficient, sorted.  *ranked* is
    set_features' frame (seq, z, __set, _rank, per channel); a channel seen
    twice in one cycle (overlapping windows) takes its larger coefficient."""
    keys = _scan_keys(ranked, scan_coeffs)
    channels = ranked.select(*_as_keys(keys), "__set", "_rank")
    return (scan_coeffs.select(*_as_keys(keys), pl.col("spec_id").cast(pl.Int64), "coeff")
            .join(channels, on=keys, how="inner")
            .join(_cycles(scan_cycles), on="spec_id", how="inner")
            .group_by("__set", "_rank", "cycle").agg(pl.col("coeff").max())
            .sort("__set", "_rank", "cycle"))


def _scan_keys(ranked, scan_coeffs):
    """What names one precursor-channel in the per-scan coefficients."""
    return ["seq", "z"] + (["time_channel"] if "time_channel" in ranked.columns
                           and "time_channel" in scan_coeffs.columns else [])


def _as_keys(keys):
    return [pl.col("z").cast(pl.Int64)] + [pl.col(c) for c in keys if c != "z"]


def _cycles(scan_cycles):
    return scan_cycles.select(pl.col("spec_id").cast(pl.Int64), "cycle")


def _correlation(a, b):
    """Pearson r of two traces, or NaN when either is flat."""
    a, b = a - a.mean(), b - b.mean()
    denominator = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denominator) if denominator > 0 else np.nan


def _overlap(a, b):
    """The share of the cycles in which either has a coefficient where both do."""
    either = (a > 0) | (b > 0)
    return float(((a > 0) & (b > 0)).sum() / either.sum()) if either.any() else np.nan


def _blocks(sets):
    """(start, end) of each run of one value in the sorted *sets*."""
    starts = np.flatnonzero(np.r_[True, sets[1:] != sets[:-1]]) if sets.size else np.zeros(0, np.int64)
    return starts, np.r_[starts[1:], sets.size]


def _summarise(out, prefix, values, ranks_from):
    """Into *out*: *values* (sets x ranks, NaN where undefined) as its
    ELUTION_SUMMARIES over the channels (<prefix>_<summary>) and, with
    RANK_ARRAYS, by rank from *ranks_from* on (<prefix>_rank<i>)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN rows: nothing to compare
        for stat in ELUTION_SUMMARIES:
            out[f"{prefix}_{stat}"] = getattr(np, f"nan{stat}")(values, axis=1)
    if RANK_ARRAYS:
        for i in range(ranks_from, values.shape[1] + 1):
            out[f"{prefix}_rank{i}"] = values[:, i - 1]


def _frame(sets, out, ranked):
    return (pl.DataFrame({"__set": sets, **out})
            .with_columns(pl.col("__set").cast(ranked["__set"].dtype))
            .with_columns(pl.col(c).fill_nan(None) for c in out))


def _ratio_sd(a, b):
    """The spread (SD) of log(b / a) over the cycles both have a coefficient
    in, or NaN with fewer than two: real channels of one peptide keep their
    abundance ratio across the peak, whatever its height."""
    both = (a > 0) & (b > 0)
    return float(np.std(np.log(b[both] / a[both]), ddof=1)) if both.sum() >= 2 else np.nan


def elution_features(ranked, scan_coeffs, scan_cycles, n_ranks):
    """Cross-channel elution and apex agreement, one row per set (__set) with a
    trace: its real channels' MS2 coefficient traces (channel_traces) over the
    cycles any of them has one in, 0 where a channel has none (JMod writes no
    zero coefficients).  *ranked* holds the real channels, ranks 1 to
    *n_ranks*.

      - elution_cycles: those cycles; elution_shared_cycles: the share of them
        in which more than one channel has a coefficient
      - elution_corr_<summary>: the ELUTION_SUMMARIES of every pair's Pearson r
      - per channel: r with the first-ranked channel (corr_to_best); the share
        of the cycles either has a coefficient in where both do (overlap_to_best,
        which says something even of traces too short to correlate); r with the
        sum of the set's other channels (corr_to_rest); the spread of its log
        ratio to the first-ranked channel over the cycles both are seen in
        (ratio_sd_to_best, _ratio_sd)
      - apex agreement.  Each channel's apex is its own: the scan get_large_prec
        chose for it (spec_id), independently of the other channels.  The set's
        apex is the peak of its summed trace, where all its channels together
        are highest.  Per channel: how many cycles its apex is from the
        first-ranked channel's (apex_from_best) and from the set's
        (apex_from_set), and its coefficient at the set's apex over its own
        largest (height_at_set_apex: 1 if it peaks there, 0 if it is not seen
        there).  apex_agree: the share of the channels whose apex is in the
        cycle most of them share

    Each per-channel value as its ELUTION_SUMMARIES over the channels
    (elution_<name>_<summary>) and, with RANK_ARRAYS, by rank.  A correlation
    is null with fewer than ELUTION_MIN_CYCLES cycles, or a flat trace.
    """
    traces = channel_traces(ranked, scan_coeffs, scan_cycles)
    sets = traces["__set"].to_numpy()
    ranks = traces["_rank"].to_numpy().astype(np.int64) - 1
    cycles = traces["cycle"].to_numpy()
    coeffs = traces["coeff"].to_numpy().astype(float)
    starts, ends = _blocks(sets)
    n_sets = starts.size

    # each channel's own apex, as a cycle: sets x ranks
    apex = np.full((n_sets, n_ranks), np.nan)
    apexes = (ranked.select("__set", "_rank", pl.col("spec_id").cast(pl.Int64))
              .join(_cycles(scan_cycles), on="spec_id", how="inner")
              if "spec_id" in ranked.columns else pl.DataFrame({"__set": [], "_rank": [], "cycle": []}))
    row_of = {s: k for k, s in enumerate(sets[starts])}
    for s, r, c in zip(apexes["__set"].to_numpy(), apexes["_rank"].to_numpy(), apexes["cycle"].to_numpy()):
        k = row_of.get(s)
        if k is not None:
            apex[k, int(r) - 1] = c

    out = {"elution_cycles": np.full(n_sets, np.nan), "elution_shared_cycles": np.full(n_sets, np.nan),
           **{f"elution_corr_{stat}": np.full(n_sets, np.nan) for stat in ELUTION_SUMMARIES},
           "elution_apex_agree": np.full(n_sets, np.nan)}
    per_channel = {name: np.full((n_sets, n_ranks), np.nan)
                   for name in ("corr_to_best", "overlap_to_best", "corr_to_rest", "ratio_sd_to_best",
                                "apex_from_best", "apex_from_set", "height_at_set_apex")}
    for k, (start, end) in enumerate(zip(starts, ends)):
        cycle_index, at = np.unique(cycles[start:end], return_inverse=True)
        matrix = np.zeros((n_ranks, cycle_index.size))
        matrix[ranks[start:end], at] = coeffs[start:end]
        seen = matrix > 0
        if not seen.any():
            continue
        present = np.flatnonzero(seen.any(axis=1))
        out["elution_cycles"][k] = matrix.shape[1]
        out["elution_shared_cycles"][k] = (seen.sum(axis=0) > 1).mean()

        # apexes
        total = matrix.sum(axis=0)
        set_apex = cycle_index[np.argmax(total)]
        own = apex[k]
        has_apex = np.isfinite(own)
        per_channel["apex_from_set"][k, has_apex] = np.abs(own[has_apex] - set_apex)
        per_channel["height_at_set_apex"][k, present] = (matrix[present, np.argmax(total)]
                                                         / matrix[present].max(axis=1))
        if has_apex.sum() > 1:
            _, counts = np.unique(own[has_apex], return_counts=True)
            out["elution_apex_agree"][k] = counts.max() / has_apex.sum()
            if has_apex[0]:
                later = has_apex.copy()
                later[0] = False
                per_channel["apex_from_best"][k, later] = np.abs(own[later] - own[0])

        if present.size < 2:
            continue
        long_enough = matrix.shape[1] >= ELUTION_MIN_CYCLES
        if long_enough:
            pairs = np.asarray([_correlation(matrix[a], matrix[b])
                                for n, a in enumerate(present) for b in present[n + 1:]])
            if np.isfinite(pairs).any():
                for stat in ELUTION_SUMMARIES:
                    out[f"elution_corr_{stat}"][k] = getattr(np, f"nan{stat}")(pairs)
        for r in present:
            if long_enough:
                per_channel["corr_to_rest"][k, r] = _correlation(matrix[r], total - matrix[r])
            if r > 0 and seen[0].any():
                per_channel["overlap_to_best"][k, r] = _overlap(matrix[0], matrix[r])
                per_channel["ratio_sd_to_best"][k, r] = _ratio_sd(matrix[0], matrix[r])
                if long_enough:
                    per_channel["corr_to_best"][k, r] = _correlation(matrix[0], matrix[r])
    for name, values in per_channel.items():
        _summarise(out, f"elution_{name}", values, 2 if name.endswith("best") else 1)
    return _frame(sets[starts], out, ranked)


def fragment_features(ranked, list_cols, label_name, n_ranks):
    """Cross-channel fragment agreement at the apex, one row per set (__set).
    *ranked* holds the real channels, ranks 1 to *n_ranks*.

    Each channel's matched fragments at its apex scan (list_cols: frag_names,
    obs_int, frag_int, frag_errors), only the channel-specific ones: those
    that span a tag site, so their m/z moves from channel to channel
    (fdr_channel.channel_specific_mask, sites read off the searched sequence,
    fdr_channel.tag_sites).  The rest have the same m/z in every channel, so
    every channel matches the same peak and agrees with the others trivially.
    A fragment of one channel stands for the same fragment of another when its
    identity (ion type, index, charge, loss, isotope: the frag code) is the
    same.

      - frag_corr_<summary>: the ELUTION_SUMMARIES, over every pair of
        channels, of the Pearson r of the log intensities of the fragments both
        matched (at least FRAGMENT_MIN_COMMON).  Corresponding fragments sit at
        nearly the same m/z, and intensity depends on where in the spectrum a
        peak is, so even a false set's channels correlate (a median of 0.83 on
        a 5-plex run, against 0.90 for real sets)
      - frag_resid_corr_<summary>: the same r of log(observed / library
        intensity).  It runs the other way (0.88 for false sets, 0.81 for real
        ones): where the observed intensities do not follow the library, the
        residuals are the library's pattern turned over, and every channel
        shares it
      - frag_overlap_<summary>: the same of the share of the channel-specific
        fragments either matched that both did
      - frag_error_range: the spread over the channels of their signed median
        fragment mass error.  Real channels of one peptide share the run's
        calibration; a false match's errors are anywhere within the tolerance
      - per channel against the first-ranked one: frag_corr_to_best,
        frag_resid_corr_to_best, frag_overlap_to_best and frag_error_from_best
        (the difference in median error), as their ELUTION_SUMMARIES and, with
        RANK_ARRAYS, by rank
      - frag_n_specific_<summary>: each channel's channel-specific fragments
        matched
    """
    from src.fdr.fdr_channel import channel_specific_mask, first_of_each, tag_sites
    frags = (ranked.select("__set", "_rank", "seq", "__fdc_idx")
             .join(list_cols.select("__fdc_idx", "frag_names", "obs_int", "frag_int", "frag_errors"),
                   on="__fdc_idx", how="left", maintain_order="left")
             .sort("__set", "_rank"))
    sets = frags["__set"].to_numpy()
    starts, ends = _blocks(sets)
    n_sets = starts.size
    ranks = frags["_rank"].to_numpy().astype(np.int64) - 1

    # each row's channel-specific fragments: {code: (log observed, log
    # library)}, and their median mass error
    specific, median_error = [], []
    for seq, codes, obs, lib, err in zip(frags["seq"], frags["frag_names"], frags["obs_int"],
                                         frags["frag_int"], frags["frag_errors"]):
        sites, n_tags, n_residues = tag_sites(seq, label_name)
        if codes is None or n_tags == 0 or len(codes) == 0:
            specific.append({})
            median_error.append(np.nan)
            continue
        codes, values, _ = first_of_each(np.asarray(codes, dtype=np.int32),
                                         np.column_stack([np.asarray(obs, dtype=float), np.asarray(lib, dtype=float),
                                                          np.asarray(err, dtype=float)]))
        keep = (channel_specific_mask(codes, n_residues, sites[0], sites[-1])
                & (values[:, 0] > 0) & (values[:, 1] > 0))
        specific.append(dict(zip(codes[keep].tolist(), np.log(values[keep, :2]).tolist())))
        median_error.append(float(np.median(values[keep, 2])) if keep.any() else np.nan)

    def compare(a, b):
        """(r of the log intensities, r of their residuals from the library,
        the overlap) of two channels' fragments."""
        common = sorted(a.keys() & b.keys())
        either = len(a.keys() | b.keys())
        overlap = len(common) / either if either else np.nan
        if len(common) < FRAGMENT_MIN_COMMON:
            return np.nan, np.nan, overlap
        x, y = np.array([a[c] for c in common]), np.array([b[c] for c in common])
        return _correlation(x[:, 0], y[:, 0]), _correlation(x[:, 0] - x[:, 1], y[:, 0] - y[:, 1]), overlap

    compared = ("corr_to_best", "resid_corr_to_best", "overlap_to_best", "error_from_best")
    out = {**{f"frag_{name}_{stat}": np.full(n_sets, np.nan)
              for name in ("corr", "resid_corr", "overlap") for stat in ELUTION_SUMMARIES},
           "frag_error_range": np.full(n_sets, np.nan)}
    per_channel = {name: np.full((n_sets, n_ranks), np.nan) for name in (*compared, "n_specific")}
    for k, (start, end) in enumerate(zip(starts, ends)):
        channel = {ranks[i]: specific[i] for i in range(start, end)}
        error = {ranks[i]: median_error[i] for i in range(start, end)}
        order = sorted(channel)
        for r in order:
            per_channel["n_specific"][k, r] = len(channel[r])
        errors = np.array([error[r] for r in order], dtype=float)
        if np.isfinite(errors).sum() > 1:
            out["frag_error_range"][k] = np.nanmax(errors) - np.nanmin(errors)
        pairs = [compare(channel[a], channel[b]) for n, a in enumerate(order) for b in order[n + 1:]]
        if pairs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for name, values in zip(("corr", "resid_corr", "overlap"), np.array(pairs, dtype=float).T):
                    for stat in ELUTION_SUMMARIES:
                        out[f"frag_{name}_{stat}"][k] = getattr(np, f"nan{stat}")(values)
        if 0 not in channel:
            continue
        for r in order[1:]:
            values = (*compare(channel[0], channel[r]), abs(error[r] - error[0]))
            for name, value in zip(compared, values):
                per_channel[name][k, r] = value
    for name, values in per_channel.items():
        _summarise(out, f"frag_{name}", values, 2 if name.endswith("best") else 1)
    return _frame(sets[starts], out, ranked)

def model_columns(features):
    """The columns of the plex-set feature table the model is fitted on."""
    return [c for c in features.columns if c not in ["__set", *_ID_COLUMNS, *SCORE_COLUMNS]]


def fit_plex_scoring(features, columns, target_decoy_ratio, model_type=None):
    """PredVal and Qvalue for every row of *features* (set_features' table),
    fitted on its *columns* (model.fit_semi_supervised).  Returns (score,
    q-values, feature importance), aligned with the rows; or None, with a
    warning, when there is no decoy set or no target one, fewer sets than
    model.CV_FOLDS, or no feature with information (model.informative_features).  Fewer than
    model.MIN_DECOYS decoy sets are fitted, with a warning that the q-values
    are coarse."""
    from src.fdr.model import CV_FOLDS, MIN_DECOYS, fit_semi_supervised, model_matrix
    is_decoy = features["is_decoy"].to_numpy().astype(bool)
    n_decoys, n_targets = int(is_decoy.sum()), int((~is_decoy).sum())
    if n_decoys == 0 or n_targets == 0:
        logger.warning(f"Plex-set scoring: no {'decoy' if n_decoys == 0 else 'target'} plex sets. "
                       f"No Qvalue")
        return None
    if n_decoys < MIN_DECOYS:
        logger.warning(f"Plex-set scoring: only {n_decoys} decoy plex sets; Qvalue is coarse")
    groups = features[GROUP_COLUMN].to_numpy()
    X = model_matrix(features, columns)
    model_type = model_type or config.score_model
    if model_type not in _NAN_MODELS:
        logger.warning(f"Plex-set scoring: the {model_type!r} model cannot take missing features; using 'xg'")
        model_type = "xg"
    if features.height < CV_FOLDS:
        logger.warning(f"Plex-set scoring: only {features.height} plex sets. No Qvalue")
        return None
    return fit_semi_supervised(X, is_decoy, groups, model_type, XGB_MAX_DEPTH, XGB_ROUNDS,
                               target_decoy_ratio=target_decoy_ratio,
                               name="Plex-set scoring", unit="target plex set")


def run_plex_scoring(rows, target_decoy_ratio, results_folder, fdr_threshold, scan_coeffs=None,
                     scan_cycles=None, list_cols=None, label_name=None):
    """The plex-set scoring for one run, into <results_folder>/scoring/:
    FEATURE_FILE (the feature table, with PredVal and Qvalue) and the scoring
    report (report.write_scoring_report).

    *rows* is the run's precursor-channels (pandas); *scan_coeffs* and *scan_cycles*, when
    given, add the elution features, and *list_cols* and *label_name* the
    fragment features (set_features).  Returns (PredVal, Qvalue), two
    Series aligned with *rows*: every row gets its set's, the decoy channel's
    rows too; NaN for a set seen only in the decoy channel, and everywhere when
    nothing was fitted.
    """
    logger.info("")
    logger.info("Plex-Set Scoring")
    group = rows.groupby(set_keys(rows.columns), sort=False).ngroup().to_numpy()
    features = set_features(rows, scan_coeffs, scan_cycles, list_cols, label_name)
    from src.fdr.report import FOLDER, write_scoring_report
    folder = os.path.join(results_folder, FOLDER)
    os.makedirs(folder, exist_ok=True)

    score_by_set = np.full(group.max() + 1 if group.size else 0, np.nan)
    q_by_set = score_by_set.copy()
    fitted = fit_plex_scoring(features, model_columns(features), target_decoy_ratio) if features.height else None
    if fitted is not None:
        score, q, importance = fitted
        sets = features["__set"].to_numpy()
        score_by_set[sets], q_by_set[sets] = score, q
        features = features.with_columns(pl.Series("PredVal", score, dtype=pl.Float64),
                                         pl.Series("Qvalue", q, dtype=pl.Float64))
        write_scoring_report(features, importance, folder, fdr_threshold, unit="plex set")
    features.drop("__set").write_parquet(os.path.join(folder, FEATURE_FILE))
    return (pd.Series(score_by_set[group], index=rows.index),
            pd.Series(q_by_set[group], index=rows.index))
