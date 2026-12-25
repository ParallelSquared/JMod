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

"""The run's MS1 quant (quantify_ms1): the plex fit of every target precursor
(ms1_cor_channels), merged onto the IDs, and gauss_r2_joint; and the quality
scores the outputs carry (ms1_quality, ms1_quality_pass)."""

import numpy as np
import pandas as pd
import polars as pl

import src.ms1_cor_channels as ms1_mod
from src import constants
from src.utils.logger import logger
from src.mass_tags import massTag
from src.ms1_cor_channels import MS1_LIST_COLUMNS, MS1_SCALAR_COLUMNS
from src.utils.chem import mass
from src.utils.io.write_results import filtered_ids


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


def add_ms1_quality(ids, experiment):
    """*ids* (pandas, the run's scored IDs after the channel FDR) with
    MS1_quality and MS1_quality_pass for its filtered IDs
    (write_results.filtered_ids), NaN for the rest: MS1_quality ranks within
    the filtered IDs, and reads the channel FDR's ChannelScore."""
    filtered = ids[filtered_ids(ids, experiment)]
    ids["MS1_quality"] = pd.Series(ms1_quality(filtered), index=filtered.index)
    ids["MS1_quality_pass"] = pd.Series(ms1_quality_pass(filtered), index=filtered.index)
    return ids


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


def ms1_quant(dat,lp,dc,mass_tag,SILAC,DIAspectra,mz_ppm,rt_tol,im_tol,experiment,timeplex=False,vote_sigma=1.0,
              with_decoy_channel=False):
    # X = fdc.iloc[:,6:-5]
    # with_decoy_channel: fit the decoy channel too, as a channel like the rest,
    # for the channel FDR's MS1 evidence (ms1_fit_with_decoy_channel) -- never
    # the run's quant

    logger.info("")
    logger.info("Performing MS1 Quantitation" + (" with the decoy channel fitted" if with_decoy_channel else ""))

    # Targets only, and (for the quant) not the decoy channel: it is a null draw
    # for the channel FDR, not a sample, and fitted with the real channels it
    # would share rows with the last of them and change their quant.  Its rows
    # come back with no MS1 quant (process_ms1_quant's left merge, then
    # fill_ms1_quant_gaps).  The channel FDR needs MS1 evidence for the null as
    # well, so it gets its own pass with the decoy channel in the fit
    real = ~dat["is_decoy"]
    if "is_decoy_channel" in dat.columns and not with_decoy_channel:
        real &= ~dat["is_decoy_channel"].astype(bool)
    fdc = dat[real].copy().reset_index(drop=True)

    #only quantify confident precs
    if experiment.unfiltered_quant: #this will not execute if you specificy --unfiltered_quant (inherently stored as false)
        fdc = fdc[fdc["Qvalue"] < experiment.fdr].reset_index(drop=True)

    if mass_tag:
        # The fit builds each set's channels from the tag, which carries the decoy
        # channel (Experiment.mass_tag, from settle): the real channels only,
        # unless the decoy channel is fitted too
        tag_to_use = (mass_tag if mass_tag.decoy_channel is None or with_decoy_channel else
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
                                     experiment=experiment,
                                     tag=tag_to_use,
                                     SILAC=SILAC,
                                     timeplex=timeplex,
                                     num_iso=constants.num_iso_ms1,
                                     num_iso_r=constants.num_iso_r,
                                     additional_scans=experiment.additional_scans,
                                     vote_sigma=vote_sigma,
                                     # Gate MS1 peaks to those co-mobile with the
                                     # precursor; inert when the data has no IM.
                                     im_tol=im_tol)

    dat = process_ms1_quant(dat, fdc, quant)

    return dat


def process_ms1_quant(dat, fdc, quant):
    """*dat* with the MS1 quant (ms1_cor_channels' frame, on fdc's rows) merged
    in on (untag_prec, channel, silac_channel), its gaps filled (fill_ms1_quant_gaps)."""
    keys = ["untag_prec", "channel", "silac_channel"]
    dat = dat.merge(pd.concat([fdc[keys], quant], axis=1), how="left", on=keys)
    return fill_ms1_quant_gaps(dat)


# Every column ms1_quant writes
MS1_QUANT_COLUMNS = MS1_SCALAR_COLUMNS + MS1_LIST_COLUMNS


def ms1_fit_with_decoy_channel(ids, with_decoy, dc, timeplex=False):
    """*ids* (the run's IDs after the quant) with every MS1 quant column taken
    from *with_decoy* instead -- ms1_quant(..., with_decoy_channel=True) on the
    same rows, so the decoy channel has the same MS1 evidence as the real ones
    -- and gauss_r2_joint recomputed from it.  For the channel FDR only: the
    run's quant and its outputs keep the real channels' own fit.

    Both frames are ms1_quant on the same IDs, a left merge on a unique key,
    so their rows are the same, in the same order; checked on the keys."""
    keys = ["untag_prec", "channel", "silac_channel"]
    if len(ids) != len(with_decoy) or not ids[keys].reset_index(drop=True).equals(
            with_decoy[keys].reset_index(drop=True)):
        raise ValueError("MS1 quant with the decoy channel: its rows are not the quant's")
    out = ids.copy()
    for c in MS1_QUANT_COLUMNS:
        if c in with_decoy.columns:
            out[c] = with_decoy[c].to_numpy()
    out["gauss_r2_joint"] = gauss_r2_joint(out, dc, timeplex)
    return out


def quantify_ms1(fdx, lp, dc, mass_tag, SILAC, spectra, mz_ppm, rt_tol, im_tol, timeplex, experiment, vote_sigma=1.0):
    """*fdx* (the scored IDs) with the MS1 quant (ms1_quant) and gauss_r2_joint
    added, the main-search scans they read (*dc*, get_large_prec's
    MainSearchRows, read for the quantified rows), and the channel FDR's IDs:
    (IDs, scans, channel IDs).  With a decoy channel the channel IDs are the
    IDs with a second quant's MS1 columns, the decoy channel fitted like the
    rest (ms1_fit_with_decoy_channel); without one, the IDs themselves."""
    # The main-search scans MS1 quant reads, for the rows it quantifies only (the
    # same selection ms1_quant makes), not every PSM of the run.  gauss_r2_joint
    # below reads a subset of these.
    _quant_rows = fdx[~fdx["is_decoy"]]
    if experiment.unfiltered_quant:
        _quant_rows = _quant_rows[_quant_rows["Qvalue"] < experiment.fdr]
    dc = dc.frame_for(_quant_rows)
    del _quant_rows

    fdx_quant = ms1_quant(fdx, lp, dc, mass_tag, SILAC, spectra, mz_ppm, rt_tol, im_tol, experiment, timeplex,
                          vote_sigma=vote_sigma)

    # Before the channel features, which use it.  It reads only ms1_quant's
    # traces, seq/z and dc, so it is the same here as after the list-column
    # merge below (a left join on a unique key: same rows, same order)
    fdx_quant["gauss_r2_joint"] = gauss_r2_joint(fdx_quant, dc, timeplex)

    # The channel FDR's MS1 evidence: a second MS1 quant with the decoy channel
    # fitted like the rest, so the null has the plex-fit features the real
    # channels have (the quant above leaves it out).  Its outputs go to the
    # channel FDR only; the run's quant stays the real channels' own fit
    channel_ids = fdx_quant
    if mass_tag is not None and mass_tag.decoy_channel is not None:
        with_decoy = ms1_quant(fdx, lp, dc, mass_tag, SILAC, spectra, mz_ppm, rt_tol, im_tol, experiment, timeplex,
                               vote_sigma=vote_sigma, with_decoy_channel=True)
        channel_ids = ms1_fit_with_decoy_channel(fdx_quant, with_decoy, dc, timeplex)
        del with_decoy
    return fdx_quant, dc, channel_ids
