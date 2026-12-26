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

"""The per-row columns of a run's IDs (add_row_features), added to
get_large_prec's kept rows before anything is scored: the sequence and
precursor keys, the channel columns, and the features the scoring reads
(the cross-channel medians and frac_shared_intensity, on runs with more
than one channel; med_frag_error and the fragment-ion correlations)."""

import re

import numpy as np
import pandas as pd
import polars as pl
from numba import njit

from src.mass_tags import plex_channels
from src.utils.parse_peptides import untag_sequences


@njit(nogil=True)
def _compute_shared_frac_jit(target_mz, target_int, other_mz_flat, mz_tol):
    """For one precursor, compute fraction of library intensity shared with other channels.

    target_mz, target_int: 1D arrays for this channel's matched library fragments
    other_mz_flat: concatenated m/z arrays from all OTHER channels of same untag_prec
    mz_tol: relative tolerance (e.g. 20e-6)

    Returns: fraction of target_int that has a match in any other channel
    """
    total_int = 0.0
    shared_int = 0.0
    for i in range(len(target_mz)):
        total_int += target_int[i]
        mz = target_mz[i]
        found = False
        for j in range(len(other_mz_flat)):
            if abs(other_mz_flat[j] - mz) / mz < mz_tol:
                found = True
                break
        if found:
            shared_int += target_int[i]
    if total_int == 0.0:
        return 0.0
    return shared_int / total_int


def _compute_frac_shared_intensity_from_polars(fdc, fdc_list_cols, mz_tol):
    """Variant that reads frag_mz/frag_int from a polars list-cols frame.

    Avoids materializing the list columns as pandas (which inflates 4-5× over
    polars). Per-group iteration converts only the small per-precursor slice
    to numpy arrays — the inner JIT function is unchanged.
    """
    n = len(fdc)
    result = np.full(n, -1.0)

    # Join untag_prec into the list-cols frame so we can group_by in polars.
    untag_lookup = pl.from_pandas(fdc[["__fdc_idx", "untag_prec"]])
    joined = fdc_list_cols.join(untag_lookup, on="__fdc_idx").select(
        "__fdc_idx", "untag_prec", "frag_mz", "frag_int"
    )

    for _, group in joined.group_by("untag_prec"):
        indices = group["__fdc_idx"].to_list()
        if len(indices) < 2:
            continue
        mz_lists = group["frag_mz"].to_list()
        int_lists = group["frag_int"].to_list()
        mz_arrays = [np.asarray(x, dtype=np.float64) if x else np.array([], dtype=np.float64)
                     for x in mz_lists]
        int_arrays = [np.asarray(x, dtype=np.float64) if x else np.array([], dtype=np.float64)
                      for x in int_lists]
        for k, fdc_idx in enumerate(indices):
            other_parts = [mz_arrays[j] for j in range(len(indices)) if j != k]
            if len(other_parts) == 0 or all(len(p) == 0 for p in other_parts):
                result[fdc_idx] = 0.0
                continue
            other_mz_flat = np.concatenate(other_parts)
            target_mz = mz_arrays[k]
            target_int = int_arrays[k]
            if len(target_mz) == 0:
                result[fdc_idx] = 0.0
                continue
            result[fdc_idx] = _compute_shared_frac_jit(
                target_mz, target_int, other_mz_flat, mz_tol
            )
    return result


def _compute_med_frag_error_from_polars(fdc_list_cols):
    """Polars-native med_frag_error computation. Returns a pandas DataFrame
    indexed by ``__fdc_idx`` with a single ``med_frag_error`` column."""
    explode_frame = fdc_list_cols.select(
        pl.col("frag_errors").explode().drop_nulls().alias("e")
    )
    if explode_frame.height > 0:
        global_median = float(explode_frame["e"].median())
    else:
        global_median = 0.0
    return fdc_list_cols.select(
        pl.col("__fdc_idx"),
        pl.col("frag_errors").list.eval(
            (pl.element() - global_median).abs()
        ).list.median().alias("med_frag_error")
    ).to_pandas()


def add_median_based_features(df, metric_columns, group_col="untag_prec", count_col="channels_matched"):
    """
    Calculate median-based features for specified metrics across groups.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        Input dataframe containing the metric columns
    metric_columns : list
        List of column names to calculate medians and differences for
    group_col : str, default="untag_prec"
        Column to group by for median calculations
    count_col : str, default="channels_matched"
        Column indicating how many channels each group has
    Returns:
    --------
    pandas.DataFrame
        DataFrame with added median and difference columns
    """
    # Make a copy to avoid modifying the original
    result_df = df.copy()
    
    for metric_col in metric_columns:
        # Calculate median for each group
        col_name = f"median_{metric_col}"
        result_df[col_name] = result_df.groupby(group_col)[metric_col].transform("median")
        
        # Set to NA for single-channel entries
        result_df.loc[result_df[count_col] == 1, col_name] = pd.NA
        
        # Calculate difference from median
        diff_col = f"diff_{metric_col}_from_median"
        result_df[diff_col] = result_df[metric_col] - result_df[col_name]
        
        # Fill NA with mean of non-NA values
        mean_val = result_df[diff_col].mean()
        result_df[diff_col] = result_df[diff_col].fillna(mean_val)
    return result_df


def add_row_features(experiment, fdc, fdc_list_cols, spectra, library, elution_fwhm, im_tol, ms2_tol):
    """*fdc* (get_large_prec's kept rows) with every per-row column added;
    *fdc_list_cols* are its list columns, by __fdc_idx.  last_aa and seq_len
    are annotations, never features (fdr_precursor.NOT_FEATURES); the channel
    FDR reads last_aa.  *im_tol* and *ms2_tol* are the run's fragment IM and m/z tolerances
    (RunState.opt_im_precision, opt_ms2_tol)."""
    mass_tag, SILAC, timeplex = experiment.mass_tag, experiment.silac_label, experiment.timeplex
    # Add standard features
    fdc["stripped_seq"] = np.array([re.sub("Decoy_","",re.sub(r"\(.*?\)","",i)) for i in fdc["seq"]])
    fdc["pep_len"] = [len(re.findall(r"([A-Z](?:\(.*?\))?)",re.sub("Decoy","",i))) for i in fdc["stripped_seq"]]
    fdc["sq_rt_error"] = np.power(fdc["rt_error"],2)
    fdc["sq_mz_error"] = np.power(fdc["mz_error"],2)

    # Handle untag_seq
    fdc["untag_seq"] = untag_sequences(fdc["seq"], mass_tag, SILAC)
    #print(fdc.columns)  # Ensure 'seq' is in fdc

    # Add untag_prec and channels_matched
    fdc["untag_prec"] = ["_".join([i[0],str(int(i[1]))]) for i in zip(fdc["untag_seq"],fdc["z"])]
    
    channel_matches_counts = fdc["untag_prec"].value_counts()
    channel_matches_counts_dict = {i:j for i,j in zip(channel_matches_counts.index,channel_matches_counts)}
    fdc["channels_matched"] = [channel_matches_counts_dict[i] for i in fdc["untag_prec"]]

    # Comparisons between a precursor's channels: its set medians (and each
    # channel's difference from them) and frac_shared_intensity, the share of
    # its library intensity in fragments shared across them.  With one channel
    # (label-free, not timeplex, whose time channels count here) there is
    # nothing to compare: the medians would be null and frac_shared_intensity
    # its -1 placeholder on every row, so neither is computed
    if plex_channels(mass_tag, SILAC) >= 2 or timeplex:
        metrics_to_process = ["gof_stats", "scribe_scores", "max_matched_residuals", "manhattan_distances"]
        fdc = add_median_based_features(fdc, metrics_to_process)
        fdc["frac_shared_intensity"] = _compute_frac_shared_intensity_from_polars(
            fdc, fdc_list_cols, mz_tol=ms2_tol
        )

    if timeplex:
        if mass_tag:
            tag_name = mass_tag.name
            tag_channel = [re.findall(rf"{tag_name}-(\d+)",i) for i in fdc.seq]
            fdc["channel"] = [str(int(t))+"_"+i[0] if len(i)>0 else str(int(t)) for i,t in zip(tag_channel,fdc.time_channel)]
        else:
            fdc["channel"] = fdc["time_channel"]
            
    elif mass_tag:
        tag_name = mass_tag.name
        ## mTRAQ label
        tag_channel = [re.findall(rf"{tag_name}-(\d+)",i) for i in fdc.seq]
        fdc["channel"] = [int(i[0]) if len(i)>0 else np.nan for i in tag_channel]

    else: 
        fdc["channel"] = 0 #if LF

    # The tag channel left empty in the sample (massTag.decoy_channel): searched
    # and fitted like any other channel, but never a real identification, so it
    # is kept out of the ID counts, the filtered outputs, the combined results
    # and the MBR library.  Only ever with plex-set scoring: a decoy channel
    # comes with two or more real ones (mass_tags.resolve_decoy_channel)
    decoy_channel = mass_tag.decoy_channel if mass_tag is not None else None
    if decoy_channel is None:
        fdc["is_decoy_channel"] = False
    elif timeplex:
        # a timeplex channel is "<time channel>_<tag channel>"
        fdc["is_decoy_channel"] = [str(c).rsplit("_", 1)[-1] == decoy_channel for c in fdc["channel"]]
    else:
        fdc["is_decoy_channel"] = fdc["channel"] == int(decoy_channel)

    if SILAC is not None:
        silac_channel = [re.findall(rf"{SILAC.name}-(\d+)",i) for i in fdc.seq]
        fdc["silac_channel"] = [int(i[0]) if len(i)>0 else np.nan for i in silac_channel] ### Note: This needs to change for multichannel SILAC
    else:
        fdc["silac_channel"] = np.nan 
        
    #this was previously in ms1_quant function.. we need it for the target/decoy classification
    _med_pd = _compute_med_frag_error_from_polars(fdc_list_cols)
    fdc = fdc.merge(_med_pd, on="__fdc_idx", how="left")
    del _med_pd


    # Fragment-ion correlation features (pairwise Pearson across MS2 scans)
    from src.fragment_correlation import compute_fragment_correlations
    corr_features = compute_fragment_correlations(
        spectra=spectra,
        library=library,
        fdc=fdc,
        fwhm=elution_fwhm,
        mz_tol=ms2_tol,
        im_tol=im_tol,
        prec_im=(fdc["prec_im"].to_numpy() if "prec_im" in fdc.columns else None),
        n_threads=experiment.threads,
    )
    # One concat rather than a column-at-a-time insert: with the IM correlation
    # block this adds 80 columns, and inserting them individually fragments the
    # frame (the PerformanceWarning pandas raises further down).
    corr_features.index = fdc.index
    fdc = pd.concat([fdc, corr_features], axis=1)

    fdc["last_aa"] = [i[-1] for i in fdc["stripped_seq"]]
    fdc["seq_len"] = [len(i) for i in fdc["stripped_seq"]]
    return fdc
