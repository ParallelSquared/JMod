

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

from src.utils.errors import JModError
from src.utils.io.read_output import get_large_prec

from sklearn.model_selection import KFold,GroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_curve,auc 
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn import preprocessing
from scipy import stats
import xgboost as xgb

import numpy as np
import polars as pl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tqdm
import re
from src.utils.parse_peptides import untag_sequences
import os
import pandas as pd

# from src.ms1_cor_channels import ms1_cor_channels
import src.ms1_cor_channels as ms1_mod

#from .mass_tags import mTRAQ, mTRAQ_02468, mTRAQ_678, tag_library
from src.utils.misc_functions import unstring_floats
from src.utils.frag_encoding import get_index

from src import config
from src.logger import logger
from src.utils.misc_functions import p_result
from src.mass_tags import massTag
from pyteomics import mass
from numba import njit


def write_full_table(df, stem, csv=False, csv_path=None):
    """Write a wide result table with every column as ``<stem>.parquet``; with ``csv`` (--write_csv) also as CSV
    (``csv_path``, default ``<stem>.csv``). A column whose values Parquet cannot type (mixed objects) is written
    as text, which is what the CSV held."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    if csv:
        df.to_csv(csv_path or stem + ".csv", index=False)
    cols = {}
    for c in df.columns:
        v = df[c]
        try:
            cols[c] = pa.array(v, from_pandas=True)
        except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError):
            cols[c] = pa.array(v.map(lambda x: None if x is None or (isinstance(x, float) and x != x) else str(x)),
                               type=pa.string())
    pq.write_table(pa.table(cols), stem + ".parquet")



# Grouping key for the cross-channel scoring features: one plexDIA set, i.e. the
# co-isolated mass-tag channels of a precursor within a single acquisition. Built
# by _plex_set_key.
PLEX_SET_COL = "plex_set"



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


def _compute_frac_shared_intensity(fdc, mz_tol, group_col="untag_prec"):
    """Compute fraction of library intensity from fragments shared across channels.

    For each ``group_col`` group with 2+ channels, compares fragment m/z lists
    across channels using relative PPM tolerance. Single-channel groups get -1.

    ``group_col`` is the plexDIA set (see :func:`_plex_set_key`): on a timeplex
    run it is scoped to one time channel, so a precursor is only ever compared
    against the channels it was co-isolated with.
    """
    result = np.full(len(fdc), -1.0)
    groups = fdc.groupby(group_col).indices

    for _group_key, indices in groups.items():
        if len(indices) < 2:
            continue

        # Collect frag_mz and frag_int arrays for all rows in this group
        mz_arrays = []
        int_arrays = []
        for idx in indices:
            mz_arr = np.array(fdc["frag_mz"].iloc[idx], dtype=np.float64)
            int_arr = np.array(fdc["frag_int"].iloc[idx], dtype=np.float64)
            mz_arrays.append(mz_arr)
            int_arrays.append(int_arr)

        for k, idx in enumerate(indices):
            # Build other_mz_flat from all channels except this one
            other_parts = [mz_arrays[j] for j in range(len(indices)) if j != k]
            if len(other_parts) == 0 or all(len(p) == 0 for p in other_parts):
                result[idx] = 0.0
                continue
            other_mz_flat = np.concatenate(other_parts)
            target_mz = mz_arrays[k]
            target_int = int_arrays[k]
            if len(target_mz) == 0:
                result[idx] = 0.0
                continue
            result[idx] = _compute_shared_frac_jit(target_mz, target_int, other_mz_flat, mz_tol)

    return result


def _compute_frac_shared_intensity_from_polars(fdc, fdc_list_cols, mz_tol,
                                               group_col="untag_prec"):
    """Variant that reads frag_mz/frag_int from a polars list-cols frame.

    Avoids materializing the list columns as pandas (which inflates 4-5× over
    polars). Per-group iteration converts only the small per-precursor slice
    to numpy arrays — the inner JIT function is unchanged.

    ``group_col`` has the same meaning as in :func:`_compute_frac_shared_intensity`.
    """
    n = len(fdc)
    result = np.full(n, -1.0)

    # Join the group key into the list-cols frame so we can group_by in polars.
    untag_lookup = pl.from_pandas(fdc[["__fdc_idx", group_col]])
    joined = fdc_list_cols.join(untag_lookup, on="__fdc_idx").select(
        "__fdc_idx", group_col, "frag_mz", "frag_int"
    )

    for _, group in joined.group_by(group_col):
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


# The fragment ordinal lives in bits [10:3] of the packed int32 fragment code
# (src/utils/frag_encoding.py). For b/y/a/c/x/z ions that ordinal is the number
# of residues in the fragment, so it is the fragment's length in amino acids.
# Spelled as //8 %256 rather than >>3 &0xFF so the same arithmetic works inside
# a polars expression.
_FRAG_IDX_DIV = 1 << 3    # == 1 << _IDX_SHIFT
_FRAG_IDX_MOD = 0xFF + 1  # == _IDX_MASK + 1


def _compute_wtd_frag_len_from_polars(fdc_list_cols):
    """Intensity-weighted mean fragment length per PSM, computed in polars.

    ``sum((b / x) * a)`` over a precursor's matched fragments, where ``a`` is
    the fragment's length in residues, ``b`` its observed MS2 intensity, and
    ``x`` the precursor's total matched MS2 intensity. Because the weights sum
    to one this is the mean fragment length weighted by observed signal.

    Stays list-native (no explode) to keep peak memory down. Returns a pandas
    frame keyed by ``__fdc_idx``.
    """
    frag_len = pl.col("frag_names").list.eval(
        (pl.element() // _FRAG_IDX_DIV) % _FRAG_IDX_MOD
    ).cast(pl.List(pl.Float64))
    # obs_int is a measured intensity so it is never negative, but a fragment
    # can come back null; those contribute no signal.
    obs = pl.col("obs_int").list.eval(pl.element().fill_null(0.0))
    total = obs.list.sum()
    return fdc_list_cols.select(
        pl.col("__fdc_idx"),
        pl.when(total > 0)
          .then((frag_len * obs).list.sum() / total)
          .otherwise(None)
          .alias("wtd_frag_len"),
    ).to_pandas()


def _compute_wtd_frag_len(frag_names, obs_int):
    """Pandas-path equivalent of :func:`_compute_wtd_frag_len_from_polars`.

    NaN where a PSM has no matched fragments or no observed signal.
    """
    frag_names = list(frag_names)
    obs_int = list(obs_int)
    out = np.full(len(frag_names), np.nan)
    for i, (codes, ints) in enumerate(zip(frag_names, obs_int)):
        if codes is None or ints is None or len(codes) == 0 or len(codes) != len(ints):
            continue
        b = np.nan_to_num(np.asarray(ints, dtype=float), nan=0.0)
        a = get_index(np.asarray(codes, dtype=np.int32)).astype(float)
        x = b.sum()
        if x > 0:
            out[i] = float((b * a).sum() / x)
    return out


def _central(vals, n):
    """The central 2n+1 values of a ";"-joined trace (all of it when n is None)."""
    v = np.array(list(map(float, vals.split(";")))) if isinstance(vals, str) else np.asarray(vals, float)
    if n is None or v.size <= 2 * n + 1:
        return v
    c = v.size // 2
    return v[c - n:c + n + 1]


def ms1_area_radius():
    """Scans either side of the voted apex that MS1_Area integrates: the MS1
    fit window without the floor ms1_cor_channels adds for the channel FDR's
    trace features (MIN_MS1_POINTS)."""
    return (max(int(config.args.apex_jitter), int(config.args.additional_scans))
            + int(config.args.plex_area_scan_radius))


def area(x, apex_idx, area_radius=1):
    """Sum of ``x`` over the apex and ``area_radius`` scans on either side"""
    return np.sum(x[max(0, apex_idx-area_radius):apex_idx+area_radius+1])


def argmax_within_radius(fitted, start_pos, radius=None, area_radius=1):
    """Pick the index with the highest ``fitted`` value within
    ``start_pos ± radius`` cycles, capped ``area_radius`` positions in from
    either edge so ``area`` always has its full window. When ``radius`` is
    ``None`` the cap is the full interior of ``fitted``.
    """
    n = len(fitted)
    if n < 2 * area_radius + 1:
        return start_pos
    lo = area_radius
    hi = n - 1 - area_radius
    if radius is not None:
        lo = max(lo, start_pos - radius)
        hi = min(hi, start_pos + radius)
    return lo + int(np.argmax(fitted[lo:hi + 1]))


def walk_to_local_max(fitted, start_pos, apex_jitter=None, area_radius=1):
    """Slide the apex from ``start_pos`` toward a local maximum, one cycle at a
    time, while strictly increasing. Capped ``area_radius`` positions in from
    either edge so the picked apex always has the full window for ``area`` to
    sum. When ``apex_jitter`` is given, the walk additionally stops
    once it has moved ``apex_jitter`` cycles from ``start_pos`` in either
    direction.

    Returns the new apex index. Identical to ``start_pos`` when the voted apex
    is already a local maximum.
    """
    n = len(fitted)
    if n < 2 * area_radius + 1:
        return start_pos
    lo_cap = area_radius
    hi_cap = n - 1 - area_radius
    if apex_jitter is not None:
        lo_cap = max(lo_cap, start_pos - apex_jitter)
        hi_cap = min(hi_cap, start_pos + apex_jitter)
    i = start_pos
    while True:
        left_ok = (i - 1 >= lo_cap)
        right_ok = (i + 1 <= hi_cap)
        left_higher = left_ok and (fitted[i - 1] > fitted[i])
        right_higher = right_ok and (fitted[i + 1] > fitted[i])
        if not (left_higher or right_higher):
            return i
        if left_higher and right_higher:
            # Voted apex is in a saddle — step toward the higher side.
            i = i - 1 if fitted[i - 1] >= fitted[i + 1] else i + 1
        elif left_higher:
            i -= 1
        else:
            i += 1


# MS1_quality: how far to trust each ID's MS1 quant (plex_Area).
# gauss_r2_joint: one Gaussian elution peak fit to the ID's MS1 and MS2
# coefficient traces together (shared center and sigma, each trace its own
# amplitude and counted equally), by grid search over center and sigma; the mean
# over the two traces of the uncentered R^2 (cos^2 of trace and Gaussian). The
# MS1 trace is plexfittrace_all over the MS1 fit window, the MS2 trace the run's
# MS2 coefficients of the same precursor on those MS1 scans (matched on
# Ms1_spec_id, 0 where there is none).
# MS1_quality = sqrt(pct(PredVal) x pct(gauss_r2_joint)), percentiles within
# the run's filtered IDs, a missing Gaussian fit counting as 0; x 0.01 when
# plex_Area == 0, which puts IDs without an MS1 quant at the bottom.
SIGMA_GRID = np.geomspace(0.3, 6.0, 40)   # Gaussian sigmas tried, in MS1 scans
SHIFT_GRID = np.linspace(-2.0, 2.0, 41)   # centers tried, in scans from the MS1 apex
NO_MS1_QUANT_FACTOR = 0.01                # MS1_quality factor when plex_Area == 0
_CHUNK = 10000  # rows scored at once, against the 1,640 Gaussians of the grid


def gauss_r2_joint(ids, dc, timeplex=False):
    """gauss_r2_joint of every row of ``ids`` (pandas, with plexfittrace_spec_all,
    plexfittrace_all and ms1_apex_scan), NaN where there is no fit: no MS1 fit
    window, or fewer than 3 scans of signal across the two traces with at least
    one in each. ``dc`` is the run's MS2 coefficients (polars: seq, z,
    Ms1_spec_id, coeff, and time_channel when ``timeplex``)."""
    out = np.full(len(ids), np.nan)
    if dc is None:
        return out
    # IDs without an MS1 quant have 0 here (ms1_quant's fillna)
    has_window = ids["plexfittrace_spec_all"].map(lambda s: isinstance(s, str) and s != "").to_numpy()
    if not has_window.any():
        return out
    df = ids[has_window]
    lens = df["plexfittrace_spec_all"].str.count(";").to_numpy() + 1
    width = int(lens.max())
    rows = np.repeat(np.arange(len(lens)), lens)
    pos = np.arange(lens.sum()) - np.repeat(np.cumsum(lens) - lens, lens)
    valid = np.arange(width)[None, :] < lens[:, None]

    def padded(col):
        values = np.full((len(lens), width), np.nan)
        values[rows, pos] = np.array(";".join(df[col]).split(";"), dtype=float)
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
    """MS1_quality of every row of ``ids``, one run's filtered IDs (pandas,
    with PredVal or, when the channel FDR was fitted, ChannelScore,
    gauss_r2_joint and plex_Area)."""
    def pct(values):  # percentile within the run; NaN stays NaN
        return values.rank(method="average") / values.count()
    id_score = ids["ChannelScore"] if ids.get("ChannelScore", pd.Series()).notna().any() else ids["PredVal"]
    score = np.sqrt(pct(id_score).fillna(0.0) * pct(ids["gauss_r2_joint"]).fillna(0.0)).to_numpy()
    return np.where(ids["plex_Area"].to_numpy() == 0, score * NO_MS1_QUANT_FACTOR, score)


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
_UNFILLED_QVALUES = ("Qvalue", "BestChannel_Qvalue", "untag_prec_Qvalue")


def fill_ms1_quant_gaps(dat):
    """*dat* with every NaN 0, as ms1_quant has always left it, except in the
    q-values: a NaN there is "not scored" (the decoy channel's Qvalue, and the
    best channel's of a set where only the decoy channel was found), and a 0
    would pass every threshold."""
    return dat.fillna({c: 0 for c in dat.columns if c not in _UNFILLED_QVALUES})


def ms1_quant(dat,lp,dc,mass_tag,SILAC,DIAspectra,mz_ppm,rt_tol,im_tol,timeplex=False,vote_sigma=1.0):
    # X = fdc.iloc[:,6:-5]
    fit_whole_MS1 = False
   
    logger.info("")
    logger.info("Performing MS1 Quantitation") 
    
    fdc = dat[~dat["is_decoy"]].copy().reset_index(drop=True)  #remove decoys
    
    #only quantify confident precs
    if config.args.unfiltered_quant: #this will not execute if you specificy --unfiltered_quant (inherently stored as false)
        fdc = fdc[fdc["BestChannel_Qvalue"] < 0.01].reset_index(drop=True)

    if timeplex:
        all_keys = [(i,j,k) for i,j,k in zip(fdc.seq,fdc.z,fdc.time_channel)]
    else:
        all_keys = [(i,j) for i,j in zip(fdc.seq,fdc.z)]

    if mass_tag:
        tag_to_use = mass_tag
    else:
        tag_to_use = massTag(rules="nK",
                            base_mass=0.00,
                            delta=[0],
                            channel_names=["0"],
                            name="no_tag",
                            compositions=mass.Composition())

    (
    group_p_corrs,
    group_ms1_traces,
    group_ms2_traces,
    group_iso_ratios,
    group_keys,
    group_fitted,
    new_output_dict,
    fake_fdc_dict
    ) = ms1_mod.ms1_cor_channels(DIAspectra, 
                                fdc, 
                                dc, 
                                mz_ppm=mz_ppm, 
                                rt_tol = rt_tol,
                                tag=tag_to_use,
                                SILAC=SILAC,
                                timeplex=timeplex,
                                num_iso = config.num_iso_ms1,
                                num_iso_r = config.num_iso_r,
                                additional_scans = config.args.additional_scans,
                                vote_sigma = vote_sigma,
                                # Gate MS1 peaks to those co-mobile with the
                                # precursor; inert when the data has no IM.
                                im_tol = im_tol,
                                fit_whole_MS1=fit_whole_MS1
                                )
    
    dat = process_ms1_quant(dat,
                            fdc,
                            all_keys,
                            group_p_corrs,
                            group_ms1_traces,
                            group_ms2_traces,
                            group_iso_ratios,
                            group_keys,
                            group_fitted,
                            new_output_dict,
                            fake_fdc_dict,
                            DIAspectra,
                            fit_whole_MS1=fit_whole_MS1
                            )

    return dat



def process_ms1_quant(dat, fdc, all_keys, group_p_corrs, group_ms1_traces, group_ms2_traces, group_iso_ratios, group_keys, group_fitted, new_output_dict, fake_fdc_dict, DIAspectra, fit_whole_MS1=False):
    
    ## create dictionary  that links keys to data so we can match the order of "fdc"
    linker_dict = {key:[group_idx,key_idx] for group_idx,keys in enumerate(group_keys) for key_idx,key in enumerate(keys)}
    
    p_corrs = [group_p_corrs[linker_dict[key][0]][linker_dict[key][1]] for key in all_keys]
    ms1_traces = [group_ms1_traces[linker_dict[key][0]][linker_dict[key][1]] for key in all_keys]
    ms2_traces = [group_ms2_traces[linker_dict[key][0]][linker_dict[key][1]] for key in all_keys]
    iso_ratios = [group_iso_ratios[linker_dict[key][0]][linker_dict[key][1]] for key in all_keys]
    extracted_keys = [group_keys[linker_dict[key][0]][linker_dict[key][1]] for key in all_keys]

    if fit_whole_MS1 is False:
        extracted_fitted = [group_fitted[linker_dict[key][0]][0][:,linker_dict[key][1]] for key in all_keys]
        extracted_fitted_specs = [group_fitted[linker_dict[key][0]][4] for key in all_keys]
        extracted_fitted_p = [group_fitted[linker_dict[key][0]][3] for key in all_keys]

    else:
        ##TODO deal with fake_fdc_dict values make sure they get properly assigned
        all_fdc_idxs = list(set(key for ms1_spec_idx in new_output_dict.keys() for key in new_output_dict[ms1_spec_idx]["mapped_pred_coeffs"].keys()))
        extracted_fitted_specs = [[] for k in all_fdc_idxs if k not in fake_fdc_dict.keys()]
        extracted_fitted_p = [[] for k in all_fdc_idxs if k not in fake_fdc_dict.keys()]
        for ms1_spec_idx in new_output_dict.keys():
            for key in new_output_dict[ms1_spec_idx]["mapped_pred_coeffs"].keys():
                if key not in fake_fdc_dict.keys():
                    extracted_fitted_specs[key].append(ms1_spec_idx)
                    extracted_fitted_p[key].append(p_result(r_sq=np.nan, p=np.nan))

        extracted_fitted = []
        for fdc_idx in all_fdc_idxs:
            if fdc_idx not in fake_fdc_dict.keys():
                fdc_coeffs = []
                for scan in extracted_fitted_specs[fdc_idx]:
                    fdc_coeffs.append(new_output_dict[scan]["mapped_pred_coeffs"][fdc_idx])
                
                extracted_fitted.append(np.array(fdc_coeffs))
    
    
    fdc["plexfitMS1"] = [np.max(i) for i in extracted_fitted]
    fdc["plexfitMS1_p"] = [j[np.argmax(i)].statistic  if type(j[np.argmax(i)])!=float else 0 for i,j in zip(extracted_fitted,extracted_fitted_p)]

    plexfittrace_idxs = [np.where([e in set(k) for e in j])[0] for i,j,k,p in zip(extracted_fitted,extracted_fitted_specs,ms2_traces,extracted_fitted_p)]
    plexfittrace = [i[j] for i,j in zip(extracted_fitted,plexfittrace_idxs)]
    plexfit_ps = [[i[k].statistic if type(i[k])!=float else 0 for k in j] for i,j in zip(extracted_fitted_p,plexfittrace_idxs)]
    # fdc["plexfitMS1_new"] = [np.max(i) for i in plexfittrace]
    fdc["plexfittrace"] = [";".join(map(str,i)) for i in plexfittrace] ###spec ids come from ms2_traces
    fdc["plexfit_ps"] = [";".join(map(str,i)) for i in plexfit_ps]
    
    fdc["plexfittrace_spec_all"] = [";".join(map(str,j)) for i,j,k,p in zip(extracted_fitted,extracted_fitted_specs,ms2_traces,extracted_fitted_p)]
    fdc["plexfittrace_all"] = [";".join(map(str,i)) for i,j,k,p in zip(extracted_fitted,extracted_fitted_specs,ms2_traces,extracted_fitted_p)]
    fdc["plexfittrace_ps_all"] = [";".join(map(str,[pi.statistic if pi==pi else np.nan for pi in p])) for i,j,k,p in zip(extracted_fitted,extracted_fitted_specs,ms2_traces,extracted_fitted_p)]
    # ms1_cor_channels fit a ±fit_radius window around the group's voted apex.
    # The voted apex is at the center of fitted/specs. Each channel can drift
    # away from that center monotonically (only while values are strictly
    # increasing), capped plex_area_scan_radius positions in from the edge so
    # area() always has its full window.
    area_radius = int(config.args.plex_area_scan_radius)
    plex_areas = []
    apex_scans = []
    for idx in range(len(fdc)):
        fitted = extracted_fitted[idx]
        specs = extracted_fitted_specs[idx]
        center = len(fitted) // 2
        # Per-channel apex selection: optionally argmax-pick a seed within
        # ±additional_scans of the group-voted center, then let the monotonic
        # walk drift from that seed within ±apex_jitter. The two knobs are
        # independent — apex_jitter still matters when free_apex is on, and
        # vice versa.
        if config.args.free_apex:
            seed = argmax_within_radius(fitted, center, radius=int(config.args.additional_scans), area_radius=area_radius)
        else:
            seed = center
        apex_pos = walk_to_local_max(fitted, seed, apex_jitter=int(config.args.apex_jitter), area_radius=area_radius)
        plex_areas.append(area(fitted, apex_pos, area_radius))
        apex_scans.append(int(specs[apex_pos]))
    fdc["plex_Area"] = plex_areas
    fdc["ms1_apex_scan"] = apex_scans
       


    
    
    fdc["ms1_cor"] = [i[0] for i in p_corrs]
    
    for idx in range(config.num_iso_r):
        iso_num = idx+1
        fdc[f"iso{iso_num}_cor"] = [i[iso_num] for i in p_corrs]
    # fdc["iso1_cor"] = [i[1] for i in p_corrs]
    # fdc["iso2_cor"] = [i[2] for i in p_corrs]
    
    # Rescale correlations from [-1,1] to [0,1] before computing product
    _ms1_cor_scaled = (fdc["ms1_cor"] + 1) / 2
    _iso1_cor_scaled = (fdc["iso1_cor"] + 1) / 2
    _iso2_cor_scaled = (fdc["iso2_cor"] + 1) / 2
    fdc["traceproduct"] = np.log10(_ms1_cor_scaled * _iso1_cor_scaled * _iso2_cor_scaled + 1e-6)
    
    # fdc["MS1_is1cor"] = [stats.pearsonr(list(i[0].values())[:10], list(i[1].values())[:10]).statistic for i in ms1_traces]
    
    
    fdc["iso_cor"] = [i[0].statistic for i in iso_ratios]
    
    fdc["MS1_Int"] = [i[2][0] for i in iso_ratios]
    fdc["MS1_Int"] = [np.linalg.lstsq(np.array(i[1])[:,np.newaxis], i[2], rcond=-1)[0][0] for i in iso_ratios]
    
    # X[np.isnan(X)]=0 ## set nans to zero (mostly for r2 values)
    fdc["all_ms1_specs"] = [";".join(map(str,trace[0].keys())) for trace in ms1_traces]
    for i in range(config.num_iso_ms1):
        fdc[f"all_ms1_iso{i}vals"] = [";".join(map(str,trace[i].values())) for trace in ms1_traces]
    # fdc["ms2_trace"] = [";".join(map(str,trace.values())) for trace in ms2_traces]
    
    # Integrate over scan *index*, not spectrum id. Scans are evenly spaced in
    # time, but the spectrum-id gap between consecutive MS1 scans is the number
    # of MS2 windows in the cycle, which is not constant: measured 8-12 on
    # JD0311_re. Using it as the x axis multiplied each precursor's area by its
    # own local cycle length, injecting pure artifact spread between precursors
    # that has nothing to do with abundance (robust SD 1.203 -> 1.181).
    # Integrate the scans the MS1 fit quantifies: the voted apex and
    # ms1_area_radius() scans either side (3 scans by default). ms1_cor_channels
    # extracts at least MIN_MS1_POINTS scans, for the channel FDR's MS1 trace
    # features; those extra scans are fitted, not quantified. Integrating the
    # whole trace made MS1_Area about 1.7x larger than over the 3 scans, by a
    # factor that depends on the peak shape. _central also PARSES the
    # ";"-joined trace strings into arrays.
    _n_area = ms1_area_radius()
    fdc["MS1_Area"] = [
        float(np.trapz(_central(vals, _n_area)))
        for vals in fdc.all_ms1_iso0vals
    ]


        # Define selected columns that we want to merge
    selected_cols = [
        "plexfitMS1", "plexfitMS1_p", "plexfittrace", "plexfit_ps",
        "plexfittrace_spec_all", "plexfittrace_all", "plexfittrace_ps_all",
        "plex_Area", "ms1_apex_scan", "ms1_cor", "traceproduct", "iso_cor", "MS1_Int",
        "all_ms1_specs", "MS1_Area"
    ] + [f"all_ms1_iso{i}vals" for i in range(config.num_iso_ms1)]
    
    # Ensure we only select columns that actually exist in fdc
    existing_cols = [col for col in selected_cols if col in fdc.columns]
    
    # Perform the merge safely
    dat = dat.merge(fdc[["untag_prec", "channel","silac_channel"] + existing_cols], how="left", on=["untag_prec", "channel","silac_channel"])
    dat = fill_ms1_quant_gaps(dat)


    return dat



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
        
        
class score_model():
    
    def __init__(self,model_type,n_splits=5,folder=None):
        self.model_type=model_type
        self.n_splits = n_splits
        self.folder = folder
                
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

                    if self.folder:
                        feature_importance = m.model.feature_importances_
                        sorted_indices = np.argsort(feature_importance, kind='stable')
                        sorted_features = np.array(X.columns)[sorted_indices]  
                        sorted_importance = feature_importance[sorted_indices]  
                    
                        fig, ax = plt.subplots(figsize=(8, len(X.columns)*0.3))                    
                        ax.barh(sorted_features, sorted_importance)
                        ax.set_title("Feature Importance")
                    
                        # Save plot
                        plt.savefig(self.folder + f"/scoring/RF{idx}_feature_importance.png", dpi=600, bbox_inches="tight")
                        # For RF models, log feature importance
                        plt.close(fig)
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
                         'min_child_weight': .5
                        }

                    # param['nthread'] = 4
                    # param['eval_metric'] = 'pre'
                    
                    m.model = xgb.train(param, dtrain=dTrain,num_boost_round=500)
                    def xg_predict(X):
                        X_convert = xgb.DMatrix(X,feature_names=list(X.columns))
                        return m.model.predict(X_convert)
                    m.__predict_fn__ = xg_predict
                    
                    if self.folder:
                        os.makedirs(os.path.join(self.folder, "scoring"), exist_ok=True)
                        fi = m.model.get_score(importance_type="gain")
                        feature_importance = np.array([fi.get(c, 0) for c in X.columns])
                        sorted_indices = np.argsort(feature_importance, kind='stable')
                        sorted_features = np.array(X.columns)[sorted_indices]
                        sorted_importance = feature_importance[sorted_indices]

                        fig, ax = plt.subplots(figsize=(8, len(X.columns)*0.3))
                        ax.barh(sorted_features, sorted_importance)
                        ax.set_title("Feature Importance")
                        plt.savefig(self.folder+f"/scoring/XGBoost{idx}_feature_importance.png",dpi=600,bbox_inches="tight")
                        plt.close(fig)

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
                         'min_child_weight': .5
                        }
                    m.model = xgb.train(param, dtrain=dTrain,num_boost_round=500)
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
    untag_prec_Qvalue, Protein_Qvalue, Channel_Qvalue and the experiment's
    global q-values (multi_run.global_qvalues).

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


# model inputs that say where in the run a row elutes (--abs_rt_features)
ABS_RT_FEATURES = ("predicted_rt", "lib_rt")
# RT error in minutes; the per-channel-scaled versions (rt_error_z_time_channel, abs_...) stay (--raw_rt_error_features)
RAW_RT_ERROR_FEATURES = ("rt_error", "sq_rt_error")


def abs_rt_mode():
    """'on', 'off_second' or 'off' (--abs_rt_features); anything else counts as 'on'."""
    v = str(getattr(config.args, "abs_rt_features", "on") or "on").strip().lower()
    return v if v in ("on", "off_second", "off") else "on"


def score_precursors(fdc, target_decoy_ratio, model_type="rf",fdr_t=0.01, folder=None, drop_abs_rt=False):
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
        Folder path for saving plots.

    Returns
    -------
    fdc : pandas.DataFrame
        Updated dataframe with prediction values and Q-values.

    The decoy channel's rows (is_decoy_channel: the tag channel left empty in
    the sample, its targets and its library decoys) are scored -- the channel
    FDR needs their PredVal -- but never trained on nor counted: a channel with
    nothing in it is no target, and its library decoys have no targets to
    stand for.  Their Qvalue is NaN.

    The tP_decoy time channel's rows (--tP_decoy_channel, src/tP_decoy.py) are
    not counted either (Qvalue NaN), but its library targets are trained on, as
    negatives: they look like "present in the other time channels, absent
    here".  Its library decoys are left out of training.
    """

    assert model_type in ["lda", "rf", "xg"], 'model_type must be one of ["lda", "rf", "xg"]'

    logger.info("Scoring IDs")


    ## Only decoys are negatives - all targets are positives
    y = np.array(~fdc["is_decoy"], dtype=int)
    is_decoy = fdc["is_decoy"].to_numpy(bool)
    real_tag = (~fdc["is_decoy_channel"].to_numpy(bool) if "is_decoy_channel" in fdc.columns
                else np.ones(len(fdc), bool))
    # --tP_decoy_channel: library targets in the tP_decoy channel are training NEGATIVES (strong siblings, nothing
    # real in their own window), library decoys in it are left out, and q-values are computed over the real
    # channels only
    from src.tP_decoy import tP_decoy_mask, tP_decoy_weight
    ph = tP_decoy_mask(fdc)
    real = real_tag & ~ph          # the rows that count: q-values are over these
    y_train = y.copy()
    w_train = None
    w_later = None                 # weights for iterations 2-3; None = one row one vote, as before the weight existed
    if ph.any():
        y_train[ph & ~is_decoy] = 0
        w_train = np.ones(len(y))
        w_train[ph & is_decoy] = 0.0
        # each tP_decoy target row weighs as much as the real time channels it stands for (--tP_decoy_weight)
        w_ph = tP_decoy_weight()
        w_train[ph & ~is_decoy] = w_ph
        if w_ph != 1.0:
            w_later = w_train
        logger.info(f"  --tP_decoy_channel: {int((ph & ~is_decoy).sum()):,} tP_decoy target rows as training negatives, "
                    f"weight {w_ph:g} each; q-values over the {int(real.sum()):,} real-channel rows")

    # exclude necessary columns
    drop_colums = ['spec_id', 'Ms1_spec_id', 'seq', 'window_mz', 'frag_names', 'frag_errors', 'frag_mz', 'frag_int', 'obs_int', 'stripped_seq',
                  'untag_seq', 'is_decoy', 'all_ms1_specs', 'all_ms1_iso0vals', 'all_ms1_iso1vals', 'all_ms1_iso2vals','all_ms1_iso3vals', 'all_ms1_iso4vals',
                  'all_ms1_iso5vals','all_ms1_iso6vals','all_ms1_iso7vals',"plexfittrace","plexfit_ps","untag_prec","plexfittrace_spec_all","plexfittrace_all",
                  "plexfittrace_ps_all",
                  "unique_frag_mz", "untag_prec",
                  "channels_matched", PLEX_SET_COL,
                  "unique_obs_int", 'MS1_Int',"MS1_Area", "iso_cor", "cosine", "traceproduct","iso1_cor","iso2_cor","ms1_cor","plexfitMS1","plexfitMS1_p","plex_Area", "untag_prec","channel","time_channel",
                  "silac_channel",
                  "unique_frag_mz",
                  "unique_obs_int",
                  "file_name",
                  "protein",
                  "is_decoy_channel",
                  # MS2 areas are reported quantities, not evidence of
                  # correctness -- dropped for the same reason plex_Area,
                  # MS1_Area and MS1_Int are, and because they measured
                  # neutral-to-worse as features.
                  "coeff_Area", "coeff_ChannelUnique_Area",
                  # single-scan value at the apex the whole plex group shares.
                  # Reported so it can be compared against the per-channel-scan
                  # value; an abundance, so never a scoring feature.
                  "coeff_CommonApex", "coeff_ChannelUnique_CommonApex",
                  # fragment-purity diagnostic: reported so it can be compared
                  # against coeff_ChannelUnique, never scored -- it is the same
                  # abundance measured two ways, so scoring on it would leak
                  # the quantity into the identification it is meant to test
                  "coeff_CU_cleanFrags", "coeff_CU_dirtyFrags",
                  "coeff_CU_cleanFrags_a0", "coeff_CU_dirtyFrags_a0",
                  "cu_purity_median_s",
                  "coeff_CU_pw1", "coeff_CU_pw2", "coeff_CU_pw4",
                  "coeff_CU_pw8", "coeff_CU_pw16",
                  "coeff_CU_pwInv", "coeff_CU_pwInv2"]
    X = fdc.drop([c for c in drop_colums if c in fdc.columns], axis=1)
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
    # --abs_rt_features off / off_second: the model does not get to see WHERE in the run the row elutes
    # (predicted RT, library RT). RT errors and RT differences stay.
    if drop_abs_rt:
        _abs = [c for c in ABS_RT_FEATURES if c in X.columns]
        X = X.drop(columns=_abs)
        logger.info(f"  --abs_rt_features: absolute retention-time inputs left out of this pass: {_abs}")

    # --raw_rt_error_features off: the model keeps the RT error scaled by its time channel's spread and loses the
    # RT error in minutes. Raw and scaled together give away the channel's spread, i.e. which channel the row is from.
    if (str(getattr(config.args, "raw_rt_error_features", "on") or "on").strip().lower() == "off"
            and "abs_rt_error_z_time_channel" in X.columns):
        _raw = [c for c in RAW_RT_ERROR_FEATURES if c in X.columns]
        X = X.drop(columns=_raw)
        logger.info(f"  --raw_rt_error_features off: left out of the model: {_raw}")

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
            sc_model = score_model(model_type, folder=folder)
            pred = sc_model.run_model(X, y_train, sample_weight=w_train, groups=fdc.stripped_seq,
                                      train_mask=real_tag)
        else:
            pep_values = np.full(len(pred), np.nan)
            pep_values[real] = estimate_pep(pred[real], is_decoy[real])

            y_filtered = y_train.copy()
            neg_mine_mask = real & (y_filtered == 1) & (pep_values >= 0.90)
            y_filtered[neg_mine_mask] = 0

            keep_mask = (real & (is_decoy | (fdc_qvalues <= 0.01) | neg_mine_mask)) | (real_tag & ph & ~is_decoy)

            n_kept = keep_mask.sum()
            n_relabeled = neg_mine_mask[keep_mask].sum()
            logger.info(f"    Kept {n_kept}/{len(keep_mask)} samples, relabeled {n_relabeled} as decoys")

            sc_model = score_model(model_type, folder=folder)
            pred = sc_model.run_model_filtered(X, y, keep_mask, y_filtered, sample_weight=w_later,
                                               groups=fdc.stripped_seq)

        if len(pred.shape) == 2:
            pred = pred[:, 1]
        # Compute q-values for this iteration (over the rows that count)
        fdc_qvalues = target_decoy_qvalues(pred, is_decoy, target_decoy_ratio, real)

    model_name = model_type

    if len(pred.shape)==2:
        output = pred[:,1]
    else:
        output = pred

    ## Use the scores to estimate the #IDs as 1% FDR
    qvalues = target_decoy_qvalues(output, is_decoy, target_decoy_ratio, real)
    # the score at 1% FDR, for the plots
    real_order = np.flatnonzero(real)[np.argsort(-output[real], kind='stable')]
    T = output[real_order[min(len(real_order)-1, np.searchsorted(qvalues[real_order], 0.01))]]
    above_t = real & (output > T)
    fdc["PredVal"] = output
    fdc["Qvalue"] = qvalues

    if folder:

        plt.subplots()
        y_log=False
        vals,bins,_ = plt.hist(output,50,log=y_log,label="All")
        # the decoy channel is neither (score_precursors' docstring)
        plt.hist(output[y.astype(bool) & real],bins,alpha=.5,log=y_log,label="Targets")
        plt.hist(output[~y.astype(bool) & real],bins,alpha=.5,log=y_log,label="Decoys")
        plt.legend()
        plt.title(model_name+ f" - Type {config.args.unmatched}")
        plt.vlines(T,0,max(vals))
        plt.savefig(folder+"/scoring/ModelScore.png",dpi=600,bbox_inches="tight")
        plt.close()



        feat = 'rt_error'
        func = np.array#np.log10#
        plt.subplots()
        vals,bins,_ = plt.hist(func([i for i in fdc[feat]]),40,label="All")
        # plt.hist([],[])
        vals,bins,_ = plt.hist(func([i for i in fdc[feat][above_t]]),bins,alpha=.5,label="1%FDR")
        vals,bins,_ = plt.hist(func([i for i in fdc[feat][~above_t & ~is_decoy & real]]),bins,alpha=.5,label="Low scoring")
        vals,bins,_ = plt.hist(func([i for i in fdc[feat][is_decoy & real]]),bins,alpha=.5,label="Decoy")
        plt.xlabel(feat)
        plt.ylabel("Frequency")
        # plt.title(model_name+ f" - Type {config.args.unmatched}")
        plt.title(model_name)
        plt.legend()
        plt.savefig(folder+"/scoring/RT_error.png",dpi=600,bbox_inches="tight")
        plt.close()


        feat = 'mz_error'
        func = np.array#np.log10#

        valid = fdc[feat] != -1
        plot_vals = fdc.loc[fdc[feat] != -1, feat]

        n_unmatched = (fdc[feat] == -1).sum()
        n_matched = (fdc[feat] != -1).sum()
        n_total = n_unmatched + n_matched

        plt.subplots()
        # vals,bins,_ = plt.hist(func([i for i in fdc[feat]]),40,label="All")
        # # plt.hist([],[])
        # vals,bins,_ = plt.hist(func([i for i in fdc[feat][above_t]]),bins,alpha=.5,label="1%FDR")
        # vals,bins,_ = plt.hist(func([i for i in fdc[feat][np.logical_and(~above_t,~fdc.is_decoy)]]),bins,alpha=.5,label="Low scoring")
        # vals,bins,_ = plt.hist(func([i for i in fdc[feat][fdc.is_decoy]]),bins,alpha=.5,label="Decoy")

        vals,bins,_ = plt.hist(func([i for i in plot_vals]),40,label="All")
        # plt.hist([],[])
        vals,bins,_ = plt.hist(func([i for i in plot_vals[above_t[valid]]]),bins,alpha=.5,label="1%FDR")
        valid_rows = valid.to_numpy()
        vals,bins,_ = plt.hist(func([i for i in plot_vals[(~above_t & ~is_decoy & real)[valid_rows]]]),bins,alpha=.5,label="Low scoring")
        vals,bins,_ = plt.hist(func([i for i in plot_vals[(is_decoy & real)[valid_rows]]]),bins,alpha=.5,label="Decoy")

        # putting a xlim so that you can see entire distribution of the mz errors better
        # xmin, xmax = plt.xlim()
        # max_abs = max(abs(xmin), abs(xmax))
        # plt.xlim(-max_abs, max_abs)

        def human_fmt(n):
            if n >= 1e6:
                return f'{n/1e6:.3f}M'
            if n >= 1e3:
                return f'{n/1e3:.1f}K'
            return str(n)

        plt.title(
            f'{human_fmt(n_matched)} / {human_fmt(n_total)} Precursors have an MS1 Error'
        )

        plt.ylabel("Frequency")
        plt.xlabel('Absolute MS1 Error')
        # plt.xlabel(feat)
        # plt.title(model_name+ f" - Type {config.args.unmatched}")
        # plt.title(model_name)
        plt.legend()
        plt.margins(x=0)
        plt.savefig(folder+"/scoring/ms1_error.png",dpi=600,bbox_inches="tight")

        plt.close()
        plt.close("all")

    return fdc


# The ID counts' FDR, in the log and Summary.txt
ID_COUNT_FDR = 0.01
_ID_COUNT_KEYS = ["file_name", "channel", "silac_channel"]


def id_counts(df, plexDIA=False):
    """The run's IDs at ID_COUNT_FDR, one row per (file, channel, SILAC
    channel), columns (kind, level), kind "Precursors" or "Proteins".  The
    real channels only: the decoy channel's IDs are none.

    Each level is what a precursor or protein in that channel must pass:
      - "own Q": its own Qvalue (a protein: Protein_Qvalue, and a precursor
        there at Qvalue)
      - "chan Q", when the run has a channel FDR: Channel_Qvalue (a
        protein: Protein_Qvalue and Protein_Channel_Qvalue)
      - "best chan Q", with *plexDIA*: BestChannel_Qvalue (a protein:
        Protein_Qvalue, and a precursor there at BestChannel_Qvalue)
    """
    real = ~df["is_decoy_channel"].astype(bool) if "is_decoy_channel" in df.columns else True
    targets = (df["is_decoy"] == False) & real
    passes = lambda column: df[column] < ID_COUNT_FDR          # NaN passes nothing
    levels = [("own Q", passes("Qvalue"), passes("Qvalue"))]
    if {"Channel_Qvalue", "Protein_Channel_Qvalue"} <= set(df.columns) and df["Channel_Qvalue"].notna().any():
        levels.append(("chan Q", passes("Channel_Qvalue"), passes("Protein_Channel_Qvalue")))
    if plexDIA:
        levels.append(("best chan Q", passes("BestChannel_Qvalue"), passes("BestChannel_Qvalue")))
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

def untag_prec_qvalues(fdx, target_decoy_ratio):
    """Each row's untag_prec_Qvalue: the run's q-value of its untagged
    precursor (its plexDIA set of channels).

    Each untagged precursor, targets and decoys apart, is scored by its best
    PredVal over its channels; those are ranked and counted as score_precursors
    counts the rows for Qvalue, with the same *target_decoy_ratio*.  Grouped
    like BestChannel_Qvalue (run, untag_prec, is_decoy).  The decoy channel's
    PredVal is not counted, as it is not for Qvalue: its rows get their set's
    q-value from the real channels, NaN for a set seen only in it.  Returns a
    Series aligned with *fdx*.
    """
    group = fdx.groupby(["file_name", "untag_prec", "is_decoy"], sort=False).ngroup().to_numpy()
    predval = fdx["PredVal"]
    if "is_decoy_channel" in fdx.columns:
        predval = predval.where(~fdx["is_decoy_channel"].astype(bool))
    best = predval.groupby(group).max().to_numpy()                        # NaN: only the decoy channel
    is_decoy = fdx["is_decoy"].groupby(group).first().to_numpy().astype(bool)
    q = target_decoy_qvalues(best, is_decoy, target_decoy_ratio, ~np.isnan(best))
    return pd.Series(q[group], index=fdx.index)


def compute_protein_FDR(df, target_decoy_ratio):
    """Protein_Qvalue onto *df*: each protein in the run, by its best precursor
    at Qvalue < 0.01 in any channel, against the library's decoy proteins."""
    logger.info("")
    logger.info("Computing Protein FDR")

  
    df["run_chan"] = df["file_name"].astype(str) + df["channel"].astype(str)+ df["silac_channel"].astype(str)
    df_seqchargeqvals = df[df["Qvalue"] < 0.01].copy().reset_index(drop=True) #filter
    df_seqchargeqvals["maxPredval"] = df_seqchargeqvals.groupby(["protein", "is_decoy"])["PredVal"].transform("max")
    df_seqchargeqvals = df_seqchargeqvals.drop_duplicates(subset=["protein", "is_decoy"]).reset_index(drop=True)

    # Each protein, target and decoy apart, ranked by its best precursor
    df_seqchargeqvals["Protein_Qvalue"] = target_decoy_qvalues(
        df_seqchargeqvals["maxPredval"].to_numpy(), df_seqchargeqvals["is_decoy"].to_numpy(), target_decoy_ratio)
    
    # Filter for non-decoy proteins and select distinct protein values
    df_seqchargeqvals_distinct = (
        df_seqchargeqvals[~df_seqchargeqvals["is_decoy"]]
        .drop_duplicates(subset=["protein"])
        [["protein", "Protein_Qvalue"]]
    )
    
    df = df.drop(columns=["Protein_Qvalue"], errors="ignore")
    df = df.merge(df_seqchargeqvals_distinct, on="protein", how="left")
    return df

def _plex_set_key(fdc, timeplex):
    """Grouping key for the cross-channel features: one plexDIA set.

    A plexDIA set is the group of channels that are multiplexed *together in one
    acquisition* — the mass-tag (mTRAQ/SILAC) channels of a given precursor, which
    are co-isolated and fragmented in the same scan. ``untag_prec`` alone is not
    that set on a timeplex run: the same precursor also appears once per TIME
    channel, and those are separate injections. Grouping on ``untag_prec`` therefore
    pools a precursor with copies of itself from other acquisitions, so
    ``median_*``/``diff_*_from_median`` measure run-to-run variation as much as
    channel-to-channel, and ``frac_shared_intensity`` counts fragment m/z overlap
    with channels that were never co-isolated (which is trivially near-total, since
    it is largely the same precursor).

    Appending ``time_channel`` scopes the key to a single plexDIA set. Off timeplex
    (or when the column is absent) there is only one acquisition and the key is
    ``untag_prec`` unchanged.

    Built as a string so that a null ``time_channel`` becomes its own stable group
    rather than being silently dropped by pandas' groupby NaN handling.
    """
    key = fdc["untag_prec"].astype(str)
    if timeplex and "time_channel" in fdc.columns:
        key = key + "|tc" + fdc["time_channel"].astype(str)
    return key


def report_id_counts(df, results_folder=None):
    """The run's ID table (id_counts), into the log and <results_folder>/Summary.txt."""
    table = id_counts(df, plexDIA=config.args.plexDIA)
    lines = id_table_lines(table, timeplex=config.args.timeplex, silac=config.args.SILAC is not None)
    logger.info("")
    for line in lines:
        logger.info(line)
    if results_folder is not None:
        with open(results_folder + '/Summary.txt', 'a') as f:
            print(*lines, sep="\n", file=f)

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


def process_data(file,spectra,library,ms1_tol,rt_tol,im_tol,target_decoy_ratio,
                 mass_tag=None,timeplex=False,SILAC=None,elution_fwhm=None,vote_sigma=1.0,
                 rt_narrow_sigmas=None,split_win=None,peak_fwhm=None):
    # peak_fwhm: the first search's median peak FWHM (min) of each time channel
    # (RunState.peak_fwhm_by_channel), which sets the feature time windows, or None;
    # ms1_tol, rt_tol, im_tol: the run's fitted tolerances (RunState.opt_*);
    # target_decoy_ratio: targets over decoys among the run's searchable entries;
    # rt_narrow_sigmas: on timeplex, the narrow sigma of each time channel's RT
    # residuals (RunState.rt_narrow_sigmas), or None;
    # split_win: for a --split_win search, the run's isolation windows and their
    # transmission (RunState.split_win), or None

    # results_folder = os.path.dirname(file)
    results_folder = os.path.dirname(os.path.dirname(file))
    mz_ppm = ms1_tol

    # After loading data and adding basic features
    _glp = get_large_prec(file, condense_output=False, timeplex=timeplex)
    # Tests monkey-patch ``get_large_prec`` to return a legacy 3-tuple; the
    # production path returns a 4-tuple with a separate polars list-cols frame.
    if len(_glp) == 4:
        lp, fdc, dc, fdc_list_cols = _glp
    else:
        lp, fdc, dc = _glp
        fdc_list_cols = None

    # Add standard features
    fdc["stripped_seq"] = np.array([re.sub("Decoy_","",re.sub("\(.*?\)","",i)) for i in fdc["seq"]])
    fdc["pep_len"] = [len(re.findall("([A-Z](?:\(.*?\))?)",re.sub("Decoy","",i))) for i in fdc["stripped_seq"]]
    fdc["sq_rt_error"] = np.power(fdc["rt_error"],2)
    fdc["sq_mz_error"] = np.power(fdc["mz_error"],2)

    # RT error standardised against the spread of the TIME CHANNEL it came from.
    # Each time channel gets its own RT model and its own residual sigma (they
    # differ by ~25% within a run), so a raw rt_error of 0.3 min is ordinary in a
    # wide channel and a 2-sigma outlier in a narrow one. Scoring on rt_error
    # alone cannot tell those apart; this makes the comparison per channel.
    _sig = rt_narrow_sigmas
    if _sig and "time_channel" in fdc.columns and "rt_error" in fdc.columns:
        _s = np.asarray(_sig, dtype=float)
        _s[~np.isfinite(_s) | (_s <= 0)] = np.nan
        _tc = pd.to_numeric(fdc["time_channel"], errors="coerce").to_numpy()
        _ok = np.isfinite(_tc) & (_tc >= 0) & (_tc < len(_s))
        _den = np.full(len(fdc), np.nan)
        _den[_ok] = _s[_tc[_ok].astype(int)]
        # fall back to the pooled spread where a channel sigma is unusable, so the
        # column is never silently all-NaN for a run
        _fallback = np.nanmedian(_s) if np.isfinite(_s).any() else np.nan
        _den = np.where(np.isfinite(_den), _den, _fallback)
        fdc["rt_error_z_time_channel"] = fdc["rt_error"].to_numpy() / _den
        fdc["abs_rt_error_z_time_channel"] = np.abs(fdc["rt_error_z_time_channel"])
        logger.info(f"per-time-channel RT z-score added (sigmas {[round(float(x),3) for x in _s]})")

    # Handle untag_seq
    fdc["untag_seq"] = untag_sequences(fdc["seq"], mass_tag, SILAC)
    #print(fdc.columns)  # Ensure 'seq' is in fdc

    # Add untag_prec and channels_matched
    fdc["untag_prec"] = ["_".join([i[0],str(int(i[1]))]) for i in zip(fdc["untag_seq"],fdc["z"])]
    
    # The cross-channel features below compare a precursor against the other
    # channels of its own plexDIA set -- the channels it was co-isolated with --
    # and NOT against its copies in other timeplex time channels, which are
    # separate acquisitions. See _plex_set_key.
    fdc[PLEX_SET_COL] = _plex_set_key(fdc, timeplex)

    channel_matches_counts = fdc[PLEX_SET_COL].value_counts()
    channel_matches_counts_dict = {i:j for i,j in zip(channel_matches_counts.index,channel_matches_counts)}
    fdc["channels_matched"] = [channel_matches_counts_dict[i] for i in fdc[PLEX_SET_COL]]

    # Use the helper function to add median-based features
    metrics_to_process = ["gof_stats", "scribe_scores", "max_matched_residuals", "manhattan_distances"]
    fdc = add_median_based_features(fdc, metrics_to_process, group_col=PLEX_SET_COL)

    # Compute frac_shared_intensity: fraction of library intensity from fragments
    # shared across the channels of the same plexDIA set
    if fdc_list_cols is not None:
        fdc["frac_shared_intensity"] = _compute_frac_shared_intensity_from_polars(
            fdc, fdc_list_cols, mz_tol=(config.args.ppm * 1e-6), group_col=PLEX_SET_COL
        )
    else:
        fdc["frac_shared_intensity"] = _compute_frac_shared_intensity(
            fdc, mz_tol=(config.args.ppm * 1e-6), group_col=PLEX_SET_COL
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
    # frag_errors stored as list columns in parquet — convert to numpy arrays
    if fdc_list_cols is not None:
        _med_pd = _compute_med_frag_error_from_polars(fdc_list_cols)
        fdc = fdc.merge(_med_pd, on="__fdc_idx", how="left")
        del _med_pd
    else:
        frag_errors = [np.array(x, dtype=float) if x is not None and len(x) > 0 else np.array([]) for x in fdc.frag_errors]
        non_empty = [i for i in frag_errors if len(i) > 0]
        median = np.median(np.concatenate(non_empty)) if non_empty else 0.0
        fdc["med_frag_error"] = [np.median(np.abs(median-i)) if len(i) > 0 else np.nan for i in frag_errors]

    # Signal-weighted mean fragment length. Each matched fragment contributes
    # its length in residues weighted by its share of the precursor's total
    # observed MS2 intensity, so a precursor whose signal sits in long fragments
    # scores high and one carrying it in short ions scores low. The _frac form
    # expresses that as a fraction of the precursor's own length, which makes it
    # comparable between a 9-mer and a 25-mer.
    if fdc_list_cols is not None:
        _wfl_pd = _compute_wtd_frag_len_from_polars(fdc_list_cols)
        fdc = fdc.merge(_wfl_pd, on="__fdc_idx", how="left")
        del _wfl_pd
    elif "frag_names" in fdc.columns and "obs_int" in fdc.columns:
        fdc["wtd_frag_len"] = _compute_wtd_frag_len(fdc["frag_names"], fdc["obs_int"])
    else:
        fdc["wtd_frag_len"] = np.nan
    fdc["wtd_frag_len_frac"] = fdc["wtd_frag_len"] / fdc["pep_len"]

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
        timeplex=timeplex,
    )
    # One concat rather than a column-at-a-time insert: with the IM correlation
    # block this adds 80 columns, and inserting them individually fragments the
    # frame (the PerformanceWarning pandas raises further down).
    corr_features.index = fdc.index
    fdc = pd.concat([fdc, corr_features], axis=1)

    # Cross-channel RT-residual consistency feature: SD of the per-PSM RT residual
    # (rt_error = observed - predicted) for each peptide, pooled across ALL timeplex
    # channels AND charge states (group = tag-stripped sequence). A peptide seen
    # consistently across channels/charges has a tight residual spread (small SD); a
    # spurious ID scatters. Grouped by is_decoy as well so targets and decoys never mix.
    # Guard: groups with < 2 finite residuals can't have a dispersion -> sentinel -1.
    from src.tP_decoy import tP_decoy_mask, rt_resid_xchannel_sd as _rt_resid_ph
    _ph = tP_decoy_mask(fdc)
    if _ph.any() and "untag_seq" in fdc.columns and "rt_error" in fdc.columns:
        # --tP_decoy_channel: real rows over real rows only; tP_decoy rows over themselves + the real rows they see
        fdc["rt_resid_xchannel_sd"] = _rt_resid_ph(fdc, _ph)
    elif "untag_seq" in fdc.columns and "rt_error" in fdc.columns:
        _grp = fdc.groupby(["untag_seq", "is_decoy"])["rt_error"]
        _sd = _grp.transform("std")              # ddof=1; NaN for n<2, skips NaN residuals
        _n = _grp.transform("count")             # count of finite residuals in the group
        fdc["rt_resid_xchannel_sd"] = np.where(_n.to_numpy() >= 2,
                                               _sd.to_numpy(), -1.0)
    else:
        fdc["rt_resid_xchannel_sd"] = -1.0

    # Channel-unique MS2 refit + cross-channel empirical-library features.
    #
    # Deliberately BEFORE scoring and with no q-value gate.  These are scoring
    # features, and a column that exists only for rows already past 1% FDR
    # predicts the label outright.  It also produces the uncompressed
    # coeff_ChannelUnique that the RT normalizer prefers as its MS2 primary.
    #
    # The per-fragment list columns are still held out of fdc at this point, so
    # this joins them back one precursor-chunk at a time rather than merging the
    # whole frame -- the slim-frame memory guard is the reason they were held
    # back, and undoing it is what previously ran large searches out of RAM.
    if getattr(config.args, "ms2_prescoring", True):
        from src.ms2_prescoring import add_prescoring_ms2
        fdc = add_prescoring_ms2(
            fdc, fdc_list_cols=fdc_list_cols, spectra=spectra,
            plexDIA=bool(config.args.plexDIA or mass_tag is not None),
            ppm=float(config.args.ppm),
            n_chunks=int(getattr(config.args, "ms2_prescoring_chunks", 12)),
            workers=int(os.environ.get("JMOD_PRESCORING_WORKERS", 0) or getattr(config.args, "threads", 1) or 1),
            want_areas=bool(getattr(config.args, "ms2_areas", True)),
            n_adjacent=int(getattr(config.args,
                                   "ms2_area_adjacent_scans", 1)),
            shared_frag_mode=str(getattr(config.args, "ms2_shared_frags",
                                         "proportional")),
            tag=mass_tag,
            # Always on: measured on JD0588 in a single-variable production
            # A/B (baseline_run vs area_run, one flag apart) it cuts
            # sample-level mean |error| 0.185 -> 0.134 and lifts the
            # compression slope 0.841 -> 0.902.  Not exposed, because there is
            # no configuration in which turning it off was better.
            isotope_correct=True,
            n_iso=int(getattr(config.args, "ms2_channel_unique_isotope_n", 5)),
            purity_diag=bool(getattr(config.args,
                                     "ms2_fragment_purity_diag", False)),
            min_siblings=int(getattr(config.args,
                                     "ms2_channel_unique_min_siblings", 0)),
            weighted_apex=bool(getattr(config.args,
                                       "ms2_weighted_common_apex", True)),
            )

    # Per-row library fragment lists (m/z, intensity) aligned with a frame, for the MS1/MS2-evidence features.
    def _frag_lists(frame):
        from src.timeplex_implied import FragStore
        if fdc_list_cols is not None and "__fdc_idx" in frame.columns:
            _codes = ["frag_names"] if "frag_names" in fdc_list_cols.columns else []
            _lc = fdc_list_cols.select(["__fdc_idx", "frag_mz", "frag_int"] + _codes).unique(
                "__fdc_idx", keep="first", maintain_order=True)
            _ix = frame["__fdc_idx"].to_numpy()
            # --split_win: without the peaks predicted in the window above
            _cc = _codes[0] if _codes else None
            return (FragStore.from_polars(_lc, "frag_mz", _ix, codes_col=_cc),
                    FragStore.from_polars(_lc, "frag_int", _ix, codes_col=_cc))
        _mz, _int = list(frame["frag_mz"]), list(frame["frag_int"])
        if "frag_names" in frame.columns:
            from src.ms2_unique_quant import own_window_fragments
            _arr = lambda v, t: np.asarray(v if v is not None else [], dtype=t)
            _, _mz, _int, _ = own_window_fragments([_arr(v, str) for v in frame["frag_names"]],
                                                   [_arr(v, float) for v in _mz], [_arr(v, float) for v in _int])
        return FragStore.from_lists(_mz), FragStore.from_lists(_int)
    _nproc = max(1, int(getattr(config.args, "threads", 1) or 1))
    try:
        _ms1_cap = float(ms1_tol) * 1e6       # JMod's optimised MS1 tolerance, ppm
    except Exception:
        _ms1_cap = None

    # --ms1_apex_features: MS1 elution evidence at every row's own apex (src/timeplex_implied.py). The scorer
    # otherwise sees no MS1 evidence at all.
    if getattr(config.args, "ms1_apex_features", False):
        from src.timeplex_implied import ms1_apex_features
        _fm, _fi = _frag_lists(fdc)
        _ap = ms1_apex_features(fdc, spectra, _fm, _fi, float(config.args.ppm), nproc=_nproc,
                                ms1_cap_ppm=_ms1_cap,
                                isotopes=bool(getattr(config.args, "ms1_isotope_features", False)),
                                windows=str(getattr(config.args, "feature_rt_windows", "auto")),
                                ph=(tP_decoy_mask(fdc) if timeplex and "time_channel" in fdc.columns else None),
                                peak_fwhm=peak_fwhm)
        _ap.index = fdc.index
        fdc = pd.concat([fdc, _ap], axis=1)
        del _fm, _fi, _ap

    fdx = score_precursors(fdc.reset_index(drop=True), target_decoy_ratio, config.score_model, config.fdr_threshold,
                          folder=results_folder, drop_abs_rt=(abs_rt_mode() == "off"))

    # --sibling_scores (timePlex): second pass with the precursor's best first-pass score in its other time
    # channels, how many are confident and how many exist. Pass-1 scores are inputs only, never features.
    # --implied_rt_features (timePlex): in the same second pass, the row's own channel measured at the RT its
    # first-pass-confident sibling channels imply (src/timeplex_implied.py).
    from src.tP_decoy import sibling_scores, report_and_drop, SIBLING_SCORE_FEATURES
    _want_sib = bool(getattr(config.args, "sibling_scores", False))
    _want_imp = bool(getattr(config.args, "implied_rt_features", False))
    if timeplex and (_want_sib or _want_imp) and "time_channel" in fdx.columns:
        _ph = tP_decoy_mask(fdx)
        if not _ph.any():
            logger.warning("--sibling_scores / --implied_rt_features without --tP_decoy_channel: sibling-informed "
                           "features can propagate IDs into channels where the precursor is absent (src/tP_decoy.py)")
        fdc2 = fdx.drop(columns=[c for c in ("PredVal", "Qvalue") if c in fdx.columns])
        added = []
        if _want_sib:
            _sib = sibling_scores(fdx, _ph)
            for c in SIBLING_SCORE_FEATURES:
                fdc2[c] = _sib[c].to_numpy()
            added += list(SIBLING_SCORE_FEATURES)
        if _want_imp:
            from src.timeplex_implied import implied_rt_features
            _fm, _fi = _frag_lists(fdx)
            _imp = implied_rt_features(fdx, _ph, spectra, _fm, _fi, float(config.args.ppm), nproc=_nproc,
                                       ms1_cap_ppm=_ms1_cap,
                                       isotopes=bool(getattr(config.args, "ms1_isotope_features", False)),
                                       windows=str(getattr(config.args, "feature_rt_windows", "auto")),
                                       peak_fwhm=peak_fwhm)
            for c in _imp.columns:
                fdc2[c] = _imp[c].to_numpy()
            added += list(_imp.columns)
            del _fm, _fi, _imp
        logger.info(f"second scoring pass: pass 1 IDs at 1% {int(((fdx.Qvalue < 0.01) & ~fdx.is_decoy & ~_ph).sum()):,}; "
                    f"rescoring with {added}")
        fdx = score_precursors(fdc2.reset_index(drop=True), target_decoy_ratio, config.score_model, config.fdr_threshold,
                              folder=results_folder, drop_abs_rt=(abs_rt_mode() != "on"))
        del fdc2

    fdx['PredVal'] = fdx['PredVal'].fillna(0)

    # --tP_decoy_channel: log the tP_decoy rate, then drop the tP_decoy rows before quant and reporting
    _ph = tP_decoy_mask(fdx)
    if _ph.any():
        fdx = report_and_drop(fdx, _ph, results_folder)

    # The decoy channel has no Qvalue (score_precursors): it stays NaN, so the
    # best channel's below takes the real channels' alone (min skips NaN), and
    # gives it to the decoy channel's rows of a set they pass
    real_rows = ~fdx["is_decoy_channel"]
    fdx.loc[real_rows, 'Qvalue'] = fdx.loc[real_rows, 'Qvalue'].fillna(1)


    # if config.args.plexDIA:
    #     if config.args.timeplex:
    #         fdx["BestChannel_Qvalue"] = fdx.groupby(["time_channel", "untag_prec", "decoy"])["Qvalue"].transform("min") #within a plexDIA set for each timechannel
    #     else:
    #         fdx["BestChannel_Qvalue"] = fdx.groupby(["file_name", "untag_prec", "decoy"])["Qvalue"].transform("min") #within a plexDIA set
    
    if config.args.plexDIA or config.args.timeplex:
        fdx["BestChannel_Qvalue"] = fdx.groupby(["file_name", "untag_prec", "is_decoy"])["Qvalue"].transform("min") #within a run
        fdx["untag_prec_Qvalue"] = untag_prec_qvalues(fdx, target_decoy_ratio)
    else:
        fdx["BestChannel_Qvalue"] = fdx["Qvalue"] #applies to no plex
        fdx["untag_prec_Qvalue"] = fdx["Qvalue"]  # one row per untagged precursor, so the same

    # Best q-value across a plexDIA set but WITHIN one time channel.
    # BestChannel_Qvalue above minimises over the whole run, so it collapses the
    # time dimension too: a precursor found confidently in T0 is reported at that
    # same q-value in every other time channel, whether or not any evidence for it
    # exists there. That makes it unusable for per-time-channel counting and for
    # carryover measurements. This column keeps the time channels independent.
    # Label-free: one row per (time_channel, untag_prec), so it equals Qvalue.
    # dropna=False so rows with a NaN time_channel keep a value instead of NaN.
    if "time_channel" in fdx.columns and {"untag_prec", "is_decoy"}.issubset(fdx.columns):
        _btp_keys = [c for c in ("file_name", "time_channel", "untag_prec", "is_decoy")
                     if c in fdx.columns]
        fdx["Best_tP_specific_channelQvalue"] = (
            fdx.groupby(_btp_keys, dropna=False)["Qvalue"].transform("min"))
    else:
        fdx["Best_tP_specific_channelQvalue"] = fdx["Qvalue"]

    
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
    from src.channel_fdr import channel_qvalues, protein_channel_qvalues, run_channel_fdr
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
    if fdc_list_cols is not None and "__fdc_idx" in fdx_quant.columns:
        _list_cols_pd = fdc_list_cols.to_pandas()
        fdx_quant = fdx_quant.merge(_list_cols_pd, on="__fdc_idx", how="left")
        del _list_cols_pd
        import gc as _gc_attach
        _gc_attach.collect()
    if "__fdc_idx" in fdx_quant.columns:
        fdx_quant = fdx_quant.drop(columns=["__fdc_idx"])

    # ---- quantitation add-ons ------------------------------------------------
    # Placed here, after the list columns are back and before the write, so the
    # normalizer can reach the per-fragment intensities as well as the scalars,
    # and so nothing upstream (scoring, FDR, protein rollup) ever sees an
    # adjusted value.

    # MS2 quant from fragments that can be assigned to a single plexDIA channel.
    # y-ions of an R-terminating peptide carry no mTRAQ tag, so they land at the
    # same m/z in every channel and their observed intensity is a superposition.
    # Skipped when the pre-scoring pass already produced the column: it fits the
    # same quantity from the same spectra, ungated, and re-running it here would
    # both cost a second pass and overwrite the ungated values with gated ones.
    if (getattr(config.args, "ms2_channel_unique", True)
            and "coeff_ChannelUnique" not in fdx_quant.columns):
        from src.ms2_unique_quant import add_channel_unique_coeff
        fdx_quant = add_channel_unique_coeff(
            fdx_quant,
            spectra=spectra,
            plexDIA=bool(config.args.plexDIA or mass_tag is not None),
            ppm=float(config.args.ppm),
            q_gate=float(getattr(config.args, "ms2_channel_unique_qvalue",
                                 0.01)),
            tag=mass_tag,
            # Always on: measured on JD0588 in a single-variable production
            # A/B (baseline_run vs area_run, one flag apart) it cuts
            # sample-level mean |error| 0.185 -> 0.134 and lifts the
            # compression slope 0.841 -> 0.902.  Not exposed, because there is
            # no configuration in which turning it off was better.
            isotope_correct=True,
            n_iso=int(getattr(config.args, "ms2_channel_unique_isotope_n", 5)))

    # --split_win: the MS2 refits read the precursor's own window only, so each
    # is low by the share of the isotope envelope that window isolated, and the
    # share differs between the tag channels of one precursor.  Put them on the
    # whole precursor (split_windows.scale_own_window_quant; the search-time
    # coeff is fitted to both windows and stays as it is).  Before the RT
    # normalization, so that its factors and the _rtnorm columns follow.
    if split_win is not None:
        from src import split_windows
        try:
            fdx_quant, _n_scaled = split_windows.scale_own_window_quant(
                fdx_quant, mass_tag, split_win["grid"], split_win["trans"], inplace=True)
        except Exception as _e:
            logger.warning(f"--split_win: the own-window MS2 refits were NOT put on the whole precursor ({_e!r}); "
                           f"coeff_ChannelUnique and the area / common-apex coefficients hold own-window values")
        else:
            if split_windows.OWN_SHARE_COLUMN in fdx_quant.columns:
                _sc = [c for c in split_windows.OWN_WINDOW_QUANT if c in fdx_quant.columns]
                _sh = fdx_quant[split_windows.OWN_SHARE_COLUMN].to_numpy(float)
                logger.info(f"--split_win: {', '.join(_sc)} divided by the share of the isotope envelope in the "
                            f"precursor's own window ({split_windows.OWN_SHARE_COLUMN}): {_n_scaled:,} of "
                            f"{len(fdx_quant):,} rows below 1, mean {np.mean(_sh):.3f}, lowest {np.min(_sh):.3f}")

    # RT-dependent quantitative normalization: one factor curve per time channel
    # for MS1 and another for MS2, applied to every reported intensity.
    if getattr(config.args, "rt_norm", True):
        from src.quant_normalization import (apply_rt_channel_normalization,
                                             config_from_args)
        _plot = (None if getattr(config.args, "no_rt_norm_plot", False)
                 else os.path.join(results_folder, "outputs", "rtnorm_qc.png"))
        fdx_quant = apply_rt_channel_normalization(
            fdx_quant,
            timeplex=timeplex,
            plexDIA=bool(config.args.plexDIA or mass_tag is not None
                         or SILAC is not None),
            cfg=config_from_args(config.args),
            spectra=spectra,
            inplace_cols=bool(getattr(config.args, "rt_norm_inplace", False)),
            plot_path=_plot,
        )

    # --ms1_fwhm: two extra columns (MS1_FWHM, minutes, and its fit R2 MS1_FWHM_R2),
    # added last so that nothing upstream -- scoring, FDR, protein rollup, quant,
    # normalization -- ever sees them.
    if getattr(config.args, "ms1_fwhm", False):
        from src.ms1_fwhm import add_ms1_fwhm
        fdx_quant = add_ms1_fwhm(fdx_quant, spectra, mz_ppm, mass_tag=mass_tag,
                                 SILAC=SILAC, timeplex=timeplex,
                                 vote_sigma=vote_sigma, elution_fwhm=elution_fwhm)

    logger.info("")
    logger.info(f"Saving Results to Folder - {os.path.abspath(results_folder)}")
    ## save to results folder
    _write_csv = bool(getattr(config.args, "write_csv", False))
    write_full_table(fdx_quant, results_folder+"/outputs/all_IDs", csv=_write_csv)
    filtered = fdx_quant[np.logical_and.reduce([~fdx_quant["is_decoy"],
                                                ~fdx_quant["is_decoy_channel"],
                                                fdx_quant["BestChannel_Qvalue"] < config.fdr_threshold])].copy()
    filtered["MS1_quality"] = ms1_quality(filtered)
    # For the parquets (all_IDs.csv is written): NaN outside the filtered IDs
    fdx_quant["MS1_quality"] = filtered["MS1_quality"]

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
    write_full_table(filtered, results_folder+"/filtered_IDs_all_columns", csv=_write_csv,
                     csv_path=results_folder+"/filtered_IDs.csv")
    # fdx_quant[np.logical_and(~fdx_quant["is_decoy"],fdx_quant["BestChannel_Qvalue"]<config.fdr_threshold)].to_csv(results_folder+"/filtered_IDs.csv",index=False)

    ### select minimum columns for parquet
    parquet_columns = ["stripped_seq","z","untag_prec","file_name","channel","is_decoy","is_decoy_channel","Qvalue", "Protein_Qvalue","PredVal","ChannelScore",
                       "protein",'BestChannel_Qvalue', 'untag_prec_Qvalue', 'Channel_Qvalue', 'Protein_Channel_Qvalue', 'plex_Area', 'MS1_quality', 'seq', 'silac_channel', 'untag_seq',"rt","mz","prec_im","coeff",
                       "time_channel",
                       'Best_tP_specific_channelQvalue',
                       # Quantities and their RT-normalized counterparts. Absent
                       # under --rt_norm_inplace (the base columns carry the
                       # normalized values then) and filtered out below either way.
                       'MS1_Area',
                       'coeff_ChannelUnique',
                       'plex_Area_rtnorm', 'MS1_Area_rtnorm',
                       'coeff_rtnorm',
                       'coeff_ChannelUnique_rtnorm',
                       'rtnorm_factor_MS1', 'rtnorm_factor_MS2',
                       'split_own_frac',            # only with --split_win
                       "coeffs",
                       'MS1_FWHM', 'MS1_FWHM_R2']   # only present under --ms1_fwhm
    parquet_columns = [i for i in parquet_columns if i in fdx_quant.columns]
    fdx_quant[parquet_columns].to_parquet(results_folder+"/outputs/all_IDs_filtered.parquet")

    # filtered IDs with parquet columns 
    filtered[parquet_columns].to_parquet(results_folder + "/filtered_IDs.parquet", index=False)
