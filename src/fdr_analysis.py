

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

from src.utils.io.read_output import get_large_prec
from src.fdr.fdr_precursor import score_precursors
from src.fdr.fdr_protein import compute_protein_FDR

import numpy as np
import polars as pl
import re
from src.utils.parse_peptides import untag_sequences
import os
import pandas as pd

# from src.ms1_cor_channels import ms1_cor_channels
import src.ms1_cor_channels as ms1_mod
from src.ms1_cor_channels import (MS1_LIST_COLUMNS, MS1_SCALAR_COLUMNS, area, argmax_within_radius,
                                  walk_to_local_max)

#from .mass_tags import mTRAQ, mTRAQ_02468, mTRAQ_678, tag_library
from src.utils.misc_functions import unstring_floats

from src import config
from src.logger import logger
from src.utils.misc_functions import p_result
from src.mass_tags import massTag
from src import mass
from numba import njit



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


SIGMA_GRID = np.geomspace(0.3, 6.0, 40)   # Gaussian sigmas tried, in MS1 scans
SHIFT_GRID = np.linspace(-2.0, 2.0, 41)   # centers tried, in scans from the MS1 apex
NO_MS1_QUANT_FACTOR = 0.01                # MS1_quality factor when plex_Area == 0
MS1_PASS_MIN_PEARSON = 0.5                # MS1_quality_pass: minimum plexfitMS1_p
_CHUNK = 10000  # rows scored at once, against the 1,640 Gaussians of the grid


def gauss_r2_joint(ids, dc, timeplex=False):
    """gauss_r2_joint of every row of ``ids`` (pandas, with plexfittrace_spec_all,
    plexfittrace_all and ms1_apex_scan), NaN where there is no fit: no MS1 fit
    window, or fewer than 3 scans of signal across the two traces with at least
    one in each. ``dc`` is the run's MS2 coefficients (polars: seq, z,
    Ms1_spec_id, coeff, and time_channel when ``timeplex``)."""
    out = np.full(len(ids), np.nan)
    # IDs without an MS1 quant have None here
    has_window = ids["plexfittrace_spec_all"].map(lambda s: isinstance(s, np.ndarray) and s.size > 0).to_numpy()
    if not has_window.any():
        return out
    df = ids[has_window]
    lens = df["plexfittrace_spec_all"].map(len).to_numpy()
    width = int(lens.max())
    rows = np.repeat(np.arange(len(lens)), lens)
    pos = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    valid = np.arange(width)[None, :] < lens[:, None]

    def padded(col):
        values = np.full((len(lens), width), np.nan)
        values[rows, pos] = np.concatenate(df[col].to_list()).astype(float)
        return values

    specs = padded("plexfittrace_spec_all")
    c = np.nan_to_num(padded("plexfittrace_all"))
    c2 = _ms2_trace(df, dc, specs, rows, pos, ["seq", "z"] + (["time_channel"] if timeplex else []))

    apex = df["ms1_apex_scan"].to_numpy(dtype=float)
    at_apex = specs == apex[:, None]
    p = np.where(at_apex.any(1), np.argmax(at_apex, 1), np.nan)

    ms1_scans, ms2_scans = (valid & (c > 0)).sum(1), (valid & (c2 > 0)).sum(1)
    enough = (ms1_scans >= 1) & (ms2_scans >= 1) & (ms1_scans + ms2_scans >= 3)
    out[has_window] = np.where(enough, _gaussian_fit_r2([c, c2], lens, p), np.nan)
    return out


def _ms2_trace(df, dc, specs, rows, pos, keys):
    """The MS2 coefficients of each row's precursor on its fit-window MS1 scans
    (``specs``), 0 where there is none. An MS1 scan can get two MS2 scans of the
    same window, as MS1 scans come a little over one DIA cycle apart; those are
    averaged."""
    schema = dc.collect_schema()
    cells = pl.DataFrame({
        "row": rows, "pos": pos,
        **{k: df[k].to_numpy()[rows] for k in keys},
        "Ms1_spec_id": specs[rows, pos].astype(np.int64),
    }, strict=False).with_columns(pl.col(k).cast(schema[k]) for k in keys + ["Ms1_spec_id"])
    hits = (cells.join(dc.select(keys + ["Ms1_spec_id", "coeff"]), on=keys + ["Ms1_spec_id"], how="inner")
                 .group_by("row", "pos").agg(pl.col("coeff").cast(pl.Float64).mean()))
    out = np.zeros(specs.shape)
    out[hits["row"].to_numpy(), hits["pos"].to_numpy()] = hits["coeff"].to_numpy()
    return out


def _gaussian_fit_r2(traces, lens, center):
    """Fit one Gaussian to the (n, width) ``traces`` (each row's first ``lens``
    scans) by grid search over center (``center`` + SHIFT_GRID, in scans) and
    SIGMA_GRID, each trace with its own non-negative amplitude. With the
    amplitude solved in closed form, least squares on a trace scaled to unit
    norm is maximizing cos^2(Gaussian, trace), so the traces count equally.
    Returns the best mean cos^2 per row, NaN where ``center`` is NaN.

    The grid of Gaussians depends only on the center and the window length,
    so the rows sharing both are scored against it at once."""
    n, width = traces[0].shape
    scan = np.arange(width, dtype=float)
    best = np.full(n, -np.inf)
    ok = np.isfinite(center)
    with np.errstate(invalid="ignore", divide="ignore"):
        for p, length in set(zip(center[ok], lens[ok])):
            mu = p + SHIFT_GRID
            g = np.exp(-0.5 * ((scan[None, None, :] - mu[None, :, None]) / SIGMA_GRID[:, None, None]) ** 2)
            g = (g * (scan < length)).reshape(-1, width)  # (sigma x center, scan)
            g_norm2 = (g ** 2).sum(1)
            group = np.flatnonzero(ok & (center == p) & (lens == length))
            for start in range(0, len(group), _CHUNK):
                rows = group[start:start + _CHUNK]
                score = sum(np.maximum(t[rows] @ g.T, 0.0) ** 2 / (g_norm2[None, :] * (t[rows] ** 2).sum(1)[:, None])
                            for t in traces)
                best[rows] = np.nan_to_num(score, nan=-np.inf).max(1)
    return np.where(ok & np.isfinite(best), best / len(traces), np.nan)


def ms1_quality(ids):
    """MS1_quality of every row of ``ids``, one run's filtered IDs (pandas, with
    the channel FDR's ChannelScore when it was fitted, or else PredVal,
    plexfitMS1_p, plex_snr and plex_Area); see the comment above
    NO_MS1_QUANT_FACTOR."""
    def pct(values):  # percentile within the run; NaN stays NaN
        return values.rank(method="average") / values.count()
    if ids.get("ChannelScore", pd.Series()).notna().any():
        id_score = ids["ChannelScore"]
    else:
        id_score = ids["PredVal"]
    parts = [pct(id_score).fillna(0.0), pct(ids["plexfitMS1_p"].clip(lower=0)).fillna(0.0),
             pct(ids["plex_snr"]).fillna(0.0)]
    score = np.power(np.prod(parts, axis=0), 1.0 / len(parts))
    return np.where(ids["plex_Area"].to_numpy() == 0, score * NO_MS1_QUANT_FACTOR, score)


def ms1_quality_pass(ids):
    """MS1_quality_pass of every row of ``ids`` (with plexfitMS1_p and
    plex_Area): MS1-quantified and plexfitMS1_p >= MS1_PASS_MIN_PEARSON."""
    return (ids["plex_Area"].to_numpy() > 0) & (ids["plexfitMS1_p"].to_numpy(dtype=float) >= MS1_PASS_MIN_PEARSON)


# lp,fdc,dc = get_large_prec(file,condense_output=False,timeplex=bool(params["timeplex"]))

# all_lp.append(lp)
# all_prec_labels.append(lp)
                       
       

### check if this processing was already done
### If so load it
### if not create it

# ID_attributes_file  = "precursor_attributes.csv"
# ID_attributes_path = results_folder+"/"+ID_attributes_file 
# if os.path.exists(ID_attributes_path):
#     fdc = pd.read_csv(ID_attributes_path)
# else:

    
# def add_attributes(fdc):
     
#     ## Add additional features
#     # X["prec_z"] = fdc["z"]
#     fdc["pep_len"] = [len(re.findall("([A-Z](?:\(.*?\))?)",i.split("_")[-1])) for i in fdc["seq"]]
#     fdc["stripped_seq"] = np.array([re.sub("\(.*?\)","",i) for i in fdc["seq"]])
#     # X["rt"] = fdc["rt"]
#     # X["coeff"] = fdc["coeff"]
#     fdc["sq_rt_error"] = np.power(fdc["rt_error"],2)
#     fdc["sq_mz_error"] = np.power(fdc["mz_error"],2)
    
    
#     return fdc


# Left NaN by ms1_quant's fill (fill_ms1_quant_gaps)
_UNFILLED_QVALUES = ("PredVal", "Qvalue")


def fill_ms1_quant_gaps(dat):
    """*dat* with every NaN 0, as ms1_quant has always left it, except in the
    score and q-value: a NaN there is "not scored" (the decoy channel's, label
    free, and a plex set's found only in the decoy channel), and a 0 would
    pass every threshold; and in the MS1 quant's per-scan arrays
    (MS1_LIST_COLUMNS), where a row without a quant has None."""
    skip = set(_UNFILLED_QVALUES) | set(MS1_LIST_COLUMNS)
    dat = dat.fillna({c: 0 for c in dat.columns if c not in skip})
    for c in MS1_LIST_COLUMNS:
        if c in dat.columns:
            dat[c] = dat[c].astype(object).where(dat[c].notna(), None)
    return dat


def ms1_quant(dat,lp,dc,mass_tag,SILAC,DIAspectra,mz_ppm,rt_tol,im_tol,timeplex=False,vote_sigma=1.0):
    # X = fdc.iloc[:,6:-5]
   
    logger.info("")
    logger.info("Performing MS1 Quantitation") 
    
    # Targets only, and not the decoy channel: it is a null draw for the channel
    # FDR, not a sample, and fitted with the real channels it would share rows
    # with the last of them and change their quant.  Its rows come back with no
    # MS1 quant (process_ms1_quant's left merge, then fill_ms1_quant_gaps).
    # TODO: the channel FDR reads its MS1 evidence (the plex-fit traces,
    # plexfitMS1_p, gauss_r2_joint, ...) from this quant, so with the decoy
    # channel left out it has none for the null and leaves those features out
    # (fdr_channel._MS1_FIT_FEATURES).  The channel FDR should compute its own MS1
    # evidence for every channel, decoy included, instead of reusing the quant's.
    real = ~dat["is_decoy"]
    if "is_decoy_channel" in dat.columns:
        real &= ~dat["is_decoy_channel"].astype(bool)
    fdc = dat[real].copy().reset_index(drop=True)
    
    #only quantify confident precs
    if config.args.unfiltered_quant: #this will not execute if you specificy --unfiltered_quant (inherently stored as false)
        fdc = fdc[fdc["Qvalue"] < 0.01].reset_index(drop=True)

    if mass_tag:
        # The fit builds each set's channels from the tag, which carries the decoy
        # channel (run_jmod resolves it into config.tag): the real channels only
        tag_to_use = (mass_tag if mass_tag.decoy_channel is None else
                      mass_tag.select_channels([c for c in mass_tag.channel_names if c != mass_tag.decoy_channel]))
    else:
        tag_to_use = massTag(rules="nK",
                            base_mass=0.00,
                            delta=[0],
                            channel_names=["0"],
                            name="no_tag",
                            compositions=mass.Composition())

    quant = ms1_mod.ms1_cor_channels(DIAspectra,
                                     fdc,
                                     dc,
                                     mz_ppm=mz_ppm,
                                     rt_tol=rt_tol,
                                     tag=tag_to_use,
                                     SILAC=SILAC,
                                     timeplex=timeplex,
                                     num_iso=config.num_iso_ms1,
                                     num_iso_r=config.num_iso_r,
                                     additional_scans=config.args.additional_scans,
                                     vote_sigma=vote_sigma,
                                     # Gate MS1 peaks to those co-mobile with the
                                     # precursor; inert when the data has no IM.
                                     im_tol=im_tol)

    dat = process_ms1_quant(dat, fdc, quant)

    return dat


def process_ms1_quant(dat, fdc, quant):
    """*dat* with the MS1 quant (ms1_cor_channels' frame, on fdc's rows) merged
    in on (untag_prec, channel, silac_channel), its gaps filled (fill_ms1_quant_gaps).
    TODO: the MS1 quant columns are merged here in fdr_analysis; ms1_quant and
    the quality scores belong in a quant module."""
    keys = ["untag_prec", "channel", "silac_channel"]
    dat = dat.merge(pd.concat([fdc[keys], quant], axis=1), how="left", on=keys)
    return fill_ms1_quant_gaps(dat)



# The ID counts' FDR, in the log and Summary.txt
ID_COUNT_FDR = 0.01
_ID_COUNT_KEYS = ["file_name", "channel", "silac_channel"]


def id_counts(df):
    """The run's IDs at ID_COUNT_FDR, one row per (file, channel, SILAC
    channel), columns (kind, level), kind "Precursors" or "Proteins".  The
    real channels only: the decoy channel's IDs are none.

    Each level is what a precursor or protein in that channel must pass:
      - "Q": the run-level q-value, Qvalue (a protein: Protein_Qvalue, and a
        precursor there at that q-value)
      - "chan Q", when the run has a channel FDR: Channel_Qvalue (a
        protein: Protein_Qvalue and Protein_Channel_Qvalue)
    """
    real = ~df["is_decoy_channel"].astype(bool) if "is_decoy_channel" in df.columns else True
    targets = (df["is_decoy"] == False) & real
    passes = lambda column: df[column] < ID_COUNT_FDR          # NaN passes nothing
    levels = [("Q", passes("Qvalue"), passes("Qvalue"))]
    if {"Channel_Qvalue", "Protein_Channel_Qvalue"} <= set(df.columns) and df["Channel_Qvalue"].notna().any():
        levels.append(("chan Q", passes("Channel_Qvalue"), passes("Protein_Channel_Qvalue")))
    counts = {}
    for kind, unit in (("Precursors", "untag_prec"), ("Proteins", "protein")):
        for label, precursor, protein in levels:
            passing = targets & (precursor if kind == "Precursors" else protein & passes("Protein_Qvalue"))
            counts[(kind, label)] = (df[passing].drop_duplicates(subset=_ID_COUNT_KEYS + [unit])
                                     .groupby(_ID_COUNT_KEYS, dropna=False).size())
    return pd.DataFrame(counts).fillna(0).astype(int)


def _key_text(value):
    """A channel as it reads: 4, not 4.0; "-" for none (a row with no SILAC label)."""
    if isinstance(value, float):
        if np.isnan(value):
            return "-"
        if value.is_integer():
            return str(int(value))
    return str(value)


def _channel_columns(channel, silac_channel, timeplex, silac):
    """The key columns of one ID-count row: ([names], [texts]).  A tagged
    timeplex channel is "<time channel>_<tag channel>": two columns."""
    channel = _key_text(channel)
    if timeplex and "_" in channel:
        names, values = ["time", "channel"], channel.split("_", 1)
    else:
        names, values = (["time"] if timeplex else ["channel"]), [channel]
    if silac:
        names, values = names + ["SILAC"], values + [_key_text(silac_channel)]
    return names, values


def _sort_key(texts):
    return tuple((0, float(t), "") if t.replace(".", "", 1).lstrip("-").isdigit() else (1, 0.0, t)
                 for t in texts)


def id_table_lines(table, timeplex=False, silac=False, gap=3):
    """*table* (id_counts) as the lines of a text table, one per file: its
    channels sorted as numbers, the totals last, and over each kind's columns
    the kind ("Precursors", "Proteins") when it has more than one."""
    if table.empty:
        return [f"IDs at {ID_COUNT_FDR:.0%} FDR: none"]
    columns = list(table.columns)
    two_levels = any(sum(k == kind for k, _ in columns) > 1 for kind, _ in columns)
    lines = []
    for file_name, rows in table.groupby(level="file_name", sort=False):
        keys = [_channel_columns(channel, silac_channel, timeplex, silac)
                for _, channel, silac_channel in rows.index]
        key_names = keys[0][0]
        body = sorted(([*values, *map(str, counts)] for (_, values), counts in zip(keys, rows.to_numpy())),
                      key=lambda row: _sort_key(row[:len(key_names)]))
        total = ["total"] + [""] * (len(key_names) - 1) + [str(int(n)) for n in rows.sum()]
        header = key_names + [label if two_levels else kind for kind, label in columns]
        widths = [max(len(row[i]) for row in [header, total, *body]) for i in range(len(header))]

        def line(cells):
            return (" " * gap).join(cell.rjust(width) for cell, width in zip(cells, widths)).rstrip()

        lines.append(f"IDs at {ID_COUNT_FDR:.0%} FDR, {os.path.basename(str(file_name))}")
        if two_levels:
            # each kind's name over its columns, from the first of them
            spans, at = [], len(key_names)
            for kind in dict.fromkeys(kind for kind, _ in columns):
                n = sum(k == kind for k, _ in columns)
                spans.append((kind, sum(widths[at:at + n]) + gap * (n - 1)))
                at += n
            lead = sum(widths[:len(key_names)]) + gap * len(key_names)
            lines.append((" " * lead + (" " * gap).join(kind.ljust(width) for kind, width in spans)).rstrip())
        lines += [line(header), *map(line, body), line(total), ""]
    return lines[:-1]

def n_real_channels(fdc):
    """How many channels the run's rows are in, the decoy channel left out: its
    (channel, SILAC channel) pairs.  1 for a label-free run."""
    real = ~fdc["is_decoy_channel"].astype(bool) if "is_decoy_channel" in fdc.columns else True
    return len(fdc.loc[real, ["channel", "silac_channel"]].drop_duplicates())


def report_id_counts(df, results_folder=None):
    """The run's ID table (id_counts): into the log, its run-level IDs alone
    (Qvalue and Protein_Qvalue); into <results_folder>/Summary.txt, those and, when the run
    has a channel FDR, its precursors and proteins at the channel q-value too."""
    table = id_counts(df)
    run_level = table[[column for column in table.columns if column[1] != "chan Q"]]
    layout = dict(timeplex=config.args.timeplex, silac=config.args.SILAC is not None)
    logger.info("")
    for line in id_table_lines(run_level, **layout):
        logger.info(line)
    if results_folder is not None:
        with open(results_folder + '/Summary.txt', 'a') as f:
            print(*id_table_lines(table, **layout), sep="\n", file=f)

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


def _write_full_parquet(df, path):
    """Write *df* to Parquet, column by column.

    Each column keeps the type pyarrow infers (lists stay lists, as the MS1
    quant's per-scan arrays do).  A column pyarrow cannot type -- an object
    column mixing numbers with strings -- is written as strings, as the CSV
    this replaces wrote everything.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _is_null(v):
        return v is None or (isinstance(v, float) and np.isnan(v))

    arrays = []
    for col in df.columns:
        try:
            arrays.append(pa.array(df[col], from_pandas=True))
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            arrays.append(pa.array([None if _is_null(v) else str(v) for v in df[col]],
                                   type=pa.string()))
    pq.write_table(pa.Table.from_arrays(arrays, names=[str(c) for c in df.columns]), path)


def _plex_set_scores(fdx, spectra, dc, fdc_list_cols, mass_tag, SILAC, target_decoy_ratio, results_folder):
    """(PredVal, Qvalue) of every row of *fdx*, its plex set's, by the plex-set
    model (fdr_plexset.run_plex_scoring), with its elution and fragment
    features: the run's per-scan coefficients (*dc*, get_large_prec's
    MainSearchRows, read here for fdx's precursors) on its DIA cycles, and the
    apex scans' fragments (*fdc_list_cols*), tagged by the mass tag or SILAC."""
    from src.fdr.fdr_channel import ms2_cycles
    from src.fdr.fdr_plexset import run_plex_scoring
    scan_cycles = ms2_cycles([spectrum.scan_num for spectrum in spectra.ms2scans],
                             [spectrum.ms1window for spectrum in spectra.ms2scans])
    # the label whose sites make a fragment channel-specific
    label = mass_tag if mass_tag is not None else SILAC
    # dc is a reader, not a frame: every scan of every scored precursor --
    # targets, decoys and the decoy channel, which the model compares
    scan_coeffs = dc.frame_for(fdx)
    return run_plex_scoring(fdx, target_decoy_ratio, results_folder, config.fdr_threshold,
                            scan_coeffs=scan_coeffs, scan_cycles=scan_cycles, list_cols=fdc_list_cols,
                            label_name=label.name if label is not None else None)


def process_data(file,spectra,library,ms1_tol,rt_tol,im_tol,target_decoy_ratio,
                 mass_tag=None,timeplex=False,SILAC=None,elution_fwhm=None,vote_sigma=1.0,
                 im_accuracy=None):
    # ms1_tol, rt_tol, im_tol: the run's fitted tolerances (RunState.opt_*);
    # target_decoy_ratio: targets over decoys among the run's searchable entries

    # file: the main search's batch parquets, read as one table
    results_folder = os.path.dirname(os.path.dirname(file[0]))
    mz_ppm = ms1_tol

    # After loading data and adding basic features
    # Apex log-prior scales, recovered from the fitted tolerances.  RT tolerance =
    # 4*sigma + 8*elution_sd (rt_alignment); IM accuracy tolerance = b*ln(100) of a
    # zero-mean Laplace core (_im_error_model).
    _rt_sigma = None
    if rt_tol and elution_fwhm:
        _rt_sigma = max((float(rt_tol) - 8.0 * float(elution_fwhm) / 2.3548200450309493) / 4.0, 1e-6)
    _im_scale = float(im_accuracy) / np.log(100.0) if im_accuracy else None
    lp, fdc, dc, fdc_list_cols = get_large_prec(file, rt_tol, timeplex=timeplex,
                                                rt_sigma=_rt_sigma, im_scale=_im_scale)

    # Add standard features
    fdc["stripped_seq"] = np.array([re.sub("Decoy_","",re.sub("\(.*?\)","",i)) for i in fdc["seq"]])
    fdc["pep_len"] = [len(re.findall("([A-Z](?:\(.*?\))?)",re.sub("Decoy","",i))) for i in fdc["stripped_seq"]]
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

    # Use the helper function to add median-based features
    metrics_to_process = ["gof_stats", "scribe_scores", "max_matched_residuals", "manhattan_distances"]
    fdc = add_median_based_features(fdc, metrics_to_process)

    # Compute frac_shared_intensity: fraction of library intensity from fragments shared across channels
    fdc["frac_shared_intensity"] = _compute_frac_shared_intensity_from_polars(
        fdc, fdc_list_cols, mz_tol=(config.args.ppm * 1e-6)
    )

    if timeplex:
        if mass_tag:
            tag_name = mass_tag.name
            tag_channel = [re.findall(f"{tag_name}-(\d+)",i) for i in fdc.seq]
            fdc["channel"] = [str(int(t))+"_"+i[0] if len(i)>0 else str(int(t)) for i,t in zip(tag_channel,fdc.time_channel)]
        else:
            fdc["channel"] = fdc["time_channel"]
            
    elif mass_tag:
        tag_name = mass_tag.name
        ## mTRAQ label
        tag_channel = [re.findall(f"{tag_name}-(\d+)",i) for i in fdc.seq]
        fdc["channel"] = [int(i[0]) if len(i)>0 else np.nan for i in tag_channel]

    else: 
        fdc["channel"] = 0 #if LF

    # The tag channel left empty in the sample (massTag.decoy_channel): searched
    # and fitted like any other channel, but never a real identification, so it
    # is kept out of the precursor scoring's training and q-values
    # (score_precursors), the ID counts, the filtered outputs, the combined
    # results and the MBR library
    decoy_channel = mass_tag.decoy_channel if mass_tag is not None else None
    if decoy_channel is None:
        fdc["is_decoy_channel"] = False
    elif timeplex:
        # a timeplex channel is "<time channel>_<tag channel>"
        fdc["is_decoy_channel"] = [str(c).rsplit("_", 1)[-1] == decoy_channel for c in fdc["channel"]]
    else:
        fdc["is_decoy_channel"] = fdc["channel"] == int(decoy_channel)

    if SILAC is not None:
        silac_channel = [re.findall(f"{SILAC.name}-(\d+)",i) for i in fdc.seq]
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
        mz_tol=(config.args.ppm * 1e-6),
        im_tol=im_tol,
        prec_im=(fdc["prec_im"].to_numpy() if "prec_im" in fdc.columns else None),
    )
    # One concat rather than a column-at-a-time insert: with the IM correlation
    # block this adds 80 columns, and inserting them individually fragments the
    # frame (the PerformanceWarning pandas raises further down).
    corr_features.index = fdc.index
    fdc = pd.concat([fdc, corr_features], axis=1)

    # The run's score and q-value, PredVal and Qvalue, which everything
    # downstream reads.  With 2 or more channels each plex set is scored as a
    # whole (fdr_plexset), and each of its rows gets the set's; label-free (one
    # channel) each precursor is scored on its own (score_precursors)
    n_channels = n_real_channels(fdc)
    if n_channels >= 2:
        logger.info(f"Scoring plex sets ({n_channels} channels)")
        fdx = fdc.reset_index(drop=True)
        fdx["PredVal"], fdx["Qvalue"] = _plex_set_scores(
            fdx, spectra, dc, fdc_list_cols, mass_tag, SILAC, target_decoy_ratio, results_folder)
    else:
        logger.info("Scoring precursors (1 channel)")
        fdx = score_precursors(fdc.reset_index(drop=True), target_decoy_ratio, config.score_model,
                               config.fdr_threshold, folder=results_folder)
        fdx['PredVal'] = fdx['PredVal'].fillna(0)
        real_rows = ~fdx["is_decoy_channel"]
        fdx.loc[real_rows, 'Qvalue'] = fdx.loc[real_rows, 'Qvalue'].fillna(1)

    # The main-search scans MS1 quant reads, for the rows it quantifies only (the
    # same selection ms1_quant makes), not every PSM of the run.  gauss_r2_joint
    # below reads a subset of these.
    _quant_rows = fdx[~fdx["is_decoy"]]
    if config.args.unfiltered_quant:
        _quant_rows = _quant_rows[_quant_rows["Qvalue"] < 0.01]
    dc = dc.frame_for(_quant_rows)
    del _quant_rows

    fdx_quant = ms1_quant(fdx, lp, dc, mass_tag, SILAC, spectra, mz_ppm, rt_tol, im_tol, timeplex,
                          vote_sigma=vote_sigma)

    fdx_quant["last_aa"] = [i[-1] for i in fdx_quant["stripped_seq"]]
    fdx_quant["seq_len"] = [len(i) for i in fdx_quant["stripped_seq"]]
    
    # have possible reannotate woth fasta here
    # fdx["org"] = np.array([";".join(orgs[[i in all_fasta_seqs[j] for j in range(3)]]) for i in fdx["stripped_seq"]])

    # Before the channel features, which use it.  It reads only ms1_quant's
    # traces, seq/z and dc, so it is the same here as after the list-column
    # merge below (a left join on a unique key: same rows, same order)
    fdx_quant["gauss_r2_joint"] = gauss_r2_joint(fdx_quant, dc, timeplex)

    # Channel-level evidence, before the list columns are merged back: it reads
    # the apex scan's fragments straight from polars, and needs ms1_quant's
    # outputs, so it sits between the two
    from src.fdr.fdr_channel import channel_qvalues, run_channel_fdr
    from src.fdr.fdr_protein import protein_channel_qvalues
    channel_features = run_channel_fdr(fdx_quant, fdc_list_cols, dc, spectra, library, mass_tag,
                                       results_folder, config.fdr_threshold,
                                       plots=config.args.channel_fdr_plots, workers=config.args.threads)
    # Into every output; nothing is filtered by it.  Only with a decoy channel
    if channel_features is not None:
        fdx_quant["Channel_Qvalue"] = channel_qvalues(fdx_quant, channel_features)
        fdx_quant["ChannelScore"] = channel_qvalues(fdx_quant, channel_features, "ChannelScore")

    # The proteins: in the run, then (with the channel FDR) in each channel.
    # compute_protein_FDR's merge keeps the rows and their order
    fdx_quant = compute_protein_FDR(fdx_quant, target_decoy_ratio=target_decoy_ratio)
    if channel_features is not None:
        logger.info("Computing Protein Channel FDR")
        fdx_quant["Protein_Channel_Qvalue"] = protein_channel_qvalues(fdx_quant, channel_features)
    report_id_counts(fdx_quant, results_folder)

    # Re-attach the list columns we held back from fdc through the heavy
    # in-memory phase. Done here, just before the CSV write, so the merge
    # only happens once and the pipeline ran on a slim frame until now.
    _list_cols_pd = fdc_list_cols.to_pandas()
    fdx_quant = fdx_quant.merge(_list_cols_pd, on="__fdc_idx", how="left").drop(columns=["__fdc_idx"])
    del _list_cols_pd
    import gc as _gc_attach
    _gc_attach.collect()

    logger.info("")
    logger.info(f"Saving Results to Folder - {os.path.abspath(results_folder)}")
    ## save to results folder
    # Every scored precursor, targets and decoys (and the decoy channel, flagged
    # by is_decoy_channel).  Parquet rather than CSV: it writes faster and far
    # smaller, and the fragment list columns stay lists.
    _write_full_parquet(fdx_quant, results_folder+"/outputs/all_precursors.parquet")
    filtered = fdx_quant[np.logical_and.reduce([~fdx_quant["is_decoy"],
                                                ~fdx_quant["is_decoy_channel"],
                                                fdx_quant["Qvalue"] < config.fdr_threshold])].copy()
    filtered["MS1_quality"] = ms1_quality(filtered)
    filtered["MS1_quality_pass"] = ms1_quality_pass(filtered)
    # For the parquets written below (all_precursors.parquet is written): NaN outside the filtered IDs
    fdx_quant["MS1_quality"] = filtered["MS1_quality"]
    fdx_quant["MS1_quality_pass"] = filtered["MS1_quality_pass"]

    # Decode packed int32 frag codes into "y5_1" / "b3-H2O_2" strings, only for
    # the FDR-passing rows since decoding is expensive. In-place reassignment
    # keeps frag_names in its parquet position adjacent to the other six
    # fragment list columns (frag_errors, frag_mz, frag_int, obs_int,
    # unique_frag_mz, unique_obs_int).
    if "frag_names" in filtered.columns:
        from src.utils.frag_encoding import decode_frag_names
        filtered["frag_names"] = [
            list(decode_frag_names(np.asarray(codes, dtype=np.int32)))
            if codes is not None and len(codes) > 0 else []
            for codes in filtered["frag_names"]
        ]
    # The filtered precursors with every column.  Parquet: the CSV this replaced
    # took ~50 s and ~1 GB on a 9-plex run.
    _write_full_parquet(filtered, results_folder+"/filtered_precursors.parquet")

    ### select minimum columns for parquet
    parquet_columns = ["stripped_seq","z","untag_prec","file_name","channel","is_decoy","is_decoy_channel","Qvalue", "Protein_Qvalue","PredVal","ChannelScore",
                       "protein", 'Channel_Qvalue', 'Protein_Channel_Qvalue', 'plex_Area', 'plex_bg', 'plex_snr', 'MS1_quality', 'MS1_quality_pass', 'seq', 'silac_channel', 'untag_seq',"rt","mz","prec_im","coeff",
                       "time_channel"]
    parquet_columns = [i for i in parquet_columns if i in fdx_quant.columns]
    fdx_quant[parquet_columns].to_parquet(results_folder+"/outputs/all_IDs_filtered.parquet")

    # filtered IDs with parquet columns 
    filtered[parquet_columns].to_parquet(results_folder + "/filtered_IDs.parquet", index=False)
