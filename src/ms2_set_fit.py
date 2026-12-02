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

"""MS2 fit of a whole plex set against the combined scan of each DIA cycle,
into <results>/only_ms2_fit/.  Experimental: written for inspection, nothing
reads it back yet.

The main search fits every MS2 scan on its own.  With narrow (2 Th) windows the
channels of a plex set mostly sit in different windows, so they are never in
the same fit and never compete for the fragments they share.  Here, for every
plex set that passed the run's FDR (as for MS1 quant), each DIA cycle's MS2
scans are combined into one spectrum -- only the scans whose isolation window
holds a precursor isotope (>= MIN_REL_ABUNDANCE of the most abundant) of some
channel of the set, decoy channel included -- and every channel's library
spectrum (as searched, with its fragment isotopes under --iso) is fitted to it
jointly, once per cycle, for the cycles within CYCLE_RADIUS of the set's MS1
voted apex.

Combining the windows makes the fit independent of how the windows cut the
precursor envelopes: every channel's isolated isotopes are all in the combined
scan, so its fragments carry their ordinary isotope envelope, which is what the
library holds.  Transmission is taken as 1 inside a window and 0 outside.

The fit's rows are the channels' predicted fragments, those within the MS2
tolerance of each other merged into one row (so a fragment two channels share
is one row); a row's observed intensity is the sum of every combined-scan peak
within tolerance of it.  Rows with no peak stay in the fit as zeros; peaks that
match no row are left out of it (and kept in the output, unmatched).  The rows
are the same in every cycle, so the matrix is written once per set.  Two fits
per cycle: scipy's NNLS, and the main search's huber_nnls_irls, which forgives
the fit falling short of an observed peak (something else can explain it).

Files (set_id links them; sets.parquet names each set):
  sets.parquet            one row per set: precursor, apex, IM, windows, cycles
  channels.parquet        set x channel: tagged seq, m/z, precursor isotopes
  library.parquet         set x channel x library fragment: the isotope library
                          as searched, each fragment's row (the matrix, long)
  rows.parquet            set x row: m/z range, the matrix row (one value per
                          channel column)
  observed.parquet        set x cycle x row: observed, fitted (both), Huber weight
  coeffs.parquet          set x cycle x channel: coefficients (both)
  fit_stats.parquet       set x cycle: scans, peaks matched, fit quality
  peak_matches.parquet    set x cycle x matched peak: its scan, index, row
  scan_peaks.parquet      every peak of every scan used, once per scan; the
                          peaks of a set's scans not in peak_matches are its
                          unmatched ones (after the IM gate on timsTOF data)
  interferers.parquet     set x rank: the N_INTERFERERS other target plex sets
                          with the largest main-search coefficient in the set's
                          scans
  main_search_coeffs.parquet  set x channel x scan: the set's own main-search
                          coefficients in its scans
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import tqdm
from scipy import optimize

from src import config
from src.logger import logger
from src.utils.frag_encoding import decode_frag_names, get_iso

OUTPUT_FOLDER = "only_ms2_fit"
CYCLE_RADIUS = 3                # cycles fitted either side of the apex cycle
MIN_REL_ABUNDANCE = 0.01        # a precursor isotope this abundant (of the most abundant) counts
MAX_PREC_ISOTOPES = 12          # precursor isotopes computed before the cut
N_INTERFERERS = 20
_SETS_PER_FLUSH = 2000


# ---------------------------------------------------------------------------
# The run's DIA layout
# ---------------------------------------------------------------------------

class ScanLayout:
    """Every MS2 scan's isolation window and DIA cycle.

    A window is its m/z range and, on ion-mobility data, its IM band; the k-th
    scan of a window (by scan number) is its cycle k, as channel_fdr.ms2_cycles
    counts them.  lo / hi / im_lo / im_hi: each window's bounds (NaN IM bounds
    without ion mobility); scans[w]: window w's scan indices (into ms2scans) by
    cycle; rt[w]: their retention times; by_scan_num: scan number -> (window,
    cycle).
    """

    def __init__(self, ms2scans):
        keys, window_of = {}, np.empty(len(ms2scans), dtype=np.int64)
        for i, s in enumerate(ms2scans):
            im_lo, im_hi = getattr(s, "im_lo", None), getattr(s, "im_hi", None)
            key = (float(s.ms1window[0]), float(s.ms1window[1]),
                   np.nan if im_lo is None else float(im_lo), np.nan if im_hi is None else float(im_hi))
            # NaN != NaN, so key the dict on a NaN-free stand-in
            window_of[i] = keys.setdefault(tuple("none" if k != k else k for k in key), len(keys))
        bounds = np.array([[np.nan if k == "none" else k for k in key] for key in keys], dtype=float)
        bounds = bounds.reshape(-1, 4)
        self.lo, self.hi, self.im_lo, self.im_hi = bounds.T
        scan_num = np.array([s.scan_num for s in ms2scans], dtype=np.int64)
        order = np.argsort(scan_num, kind="stable")
        self.scans = [order[window_of[order] == w] for w in range(len(keys))]
        self.rt = [np.array([ms2scans[i].RT for i in idx], dtype=float) for idx in self.scans]
        self.scan_num = scan_num
        self.by_scan_num = {int(scan_num[i]): (w, c) for w, idx in enumerate(self.scans)
                            for c, i in enumerate(idx)}

    def windows_holding(self, mzs, prec_im=np.nan, im_tol=0.0):
        """The windows whose m/z range holds any of *mzs* (and, where windows
        have an IM band and *prec_im* is known, whose band holds prec_im within
        im_tol), and for each m/z the first window holding it (-1 for none)."""
        mzs = np.asarray(mzs, dtype=float)
        inside = (mzs[:, None] >= self.lo[None, :]) & (mzs[:, None] <= self.hi[None, :])
        has_band = np.isfinite(self.im_lo)
        if np.isfinite(prec_im) and has_band.any():
            in_band = ~has_band | ((prec_im >= self.im_lo - im_tol) & (prec_im <= self.im_hi + im_tol))
            inside &= in_band[None, :]
        first = np.where(inside.any(axis=1), inside.argmax(axis=1), -1)
        return np.flatnonzero(inside.any(axis=0)), first

    def nearest_cycle(self, window, rt):
        """Window *window*'s cycle nearest *rt*."""
        return int(np.argmin(np.abs(self.rt[window] - rt)))


# ---------------------------------------------------------------------------
# The fit, for one set and one cycle
# ---------------------------------------------------------------------------

def build_rows(mz, col, intensity, n_cols, tol):
    """The fit's rows from the channels' library fragments (*mz*, the column
    *col* each belongs to, its *intensity*): fragments within *tol* (relative)
    of the previous one, in m/z order, share a row.

    Returns (each fragment's row, the matrix: rows x n_cols, summing a
    column's fragments in one row, each row's lowest and highest m/z within
    tolerance of a member, and its mean member m/z).  Rows are in m/z order and
    disjoint, so their bounds increase together.
    """
    mz = np.asarray(mz, dtype=float)
    order = np.argsort(mz, kind="stable")
    sorted_mz = mz[order]
    new_row = np.ones(mz.size, dtype=bool)
    new_row[1:] = np.diff(sorted_mz) > tol * sorted_mz[1:]
    row_sorted = np.cumsum(new_row) - 1
    row = np.empty(mz.size, dtype=np.int64)
    row[order] = row_sorted
    n_rows = int(row_sorted[-1]) + 1 if mz.size else 0
    M = np.zeros((n_rows, n_cols))
    np.add.at(M, (row, np.asarray(col, dtype=np.int64)), np.asarray(intensity, dtype=float))
    lo = np.full(n_rows, np.inf)
    hi = np.full(n_rows, -np.inf)
    np.minimum.at(lo, row, mz * (1 - tol))
    np.maximum.at(hi, row, mz * (1 + tol))
    centre = np.bincount(row, weights=mz, minlength=n_rows) / np.maximum(np.bincount(row, minlength=n_rows), 1)
    return row, M, lo, hi, centre


def assign_peaks(peak_mz, row_lo, row_hi):
    """The row each peak falls in (-1 for none); a peak in two rows' ranges
    goes to the first, as MS1 quant's rows take them."""
    peak_mz = np.asarray(peak_mz, dtype=float)
    if row_hi.size == 0:
        return np.full(peak_mz.size, -1, dtype=np.int64)
    at = np.searchsorted(row_hi, peak_mz, side="left")
    ok = at < row_hi.size
    at_c = np.minimum(at, row_hi.size - 1)
    ok &= row_lo[at_c] <= peak_mz
    return np.where(ok, at_c, -1).astype(np.int64)


def fit_nnls(M, y):
    """scipy's NNLS of *y* on *M*'s columns."""
    if not np.any(y > 0) or M.size == 0:
        return np.zeros(M.shape[1])
    return optimize.nnls(M, y)[0]


def fit_huber(M, y):
    """The main search's fit (spectral_fitting.huber_nnls_irls) of *y* on
    *M*'s columns: a near-zero elastic net, then a Tukey-reweighted refit that
    forgives under-predicted observed peaks.  Returns (coefficients, each
    row's final weight)."""
    from src.spectral_fitting import huber_nnls_irls
    if not np.any(y > 0) or M.size == 0:
        return np.zeros(M.shape[1]), np.ones(M.shape[0])
    rows, cols = np.nonzero(M)
    result = huber_nnls_irls(M[rows, cols].astype(np.float64), rows.astype(np.int32), cols.astype(np.int32),
                             M.shape[0], M.shape[1], np.asarray(y, dtype=np.float64))
    return np.asarray(result["x"], dtype=float), np.asarray(result["weights"], dtype=float)


def fit_quality(fitted, y):
    """(Pearson, cosine, residual sum of squares) of *fitted* against *y*
    over the rows; NaN where undefined."""
    if fitted.size < 2:
        return np.nan, np.nan, np.nan
    rss = float(((fitted - y) ** 2).sum())
    nf, ny = np.linalg.norm(fitted), np.linalg.norm(y)
    cosine = float(fitted @ y / (nf * ny)) if nf > 0 and ny > 0 else np.nan
    pearson = float(np.corrcoef(fitted, y)[0, 1]) if fitted.std() > 0 and y.std() > 0 else np.nan
    return pearson, cosine, rss


# ---------------------------------------------------------------------------
# One plex set
# ---------------------------------------------------------------------------

def _channel_label(seq, tag):
    import re
    found = re.findall(rf"{tag.name}-(\d+)", seq) if tag is not None else []
    return found[0] if found else None


def _set_apex(rows, ms1_rt):
    """The set's apex (MS1 scan, RT, source): the MS1 quant's voted apex (the
    centre of its fit window, as _channel_outputs takes it), else the MS1 scan
    of the main search's best channel."""
    for spec in rows["plexfittrace_spec_all"] if "plexfittrace_spec_all" in rows else []:
        if spec is not None and hasattr(spec, "__len__") and len(spec):
            scan = int(spec[len(spec) // 2])
            if scan in ms1_rt:
                return scan, ms1_rt[scan], "ms1_voted"
    best = rows.loc[rows["coeff"].idxmax()]
    scan = int(best["Ms1_spec_id"])
    return scan, ms1_rt.get(scan, float(best["rt"])), "ms2_best"


def fit_set(set_id, rows, ctx):
    """Every table's rows for one plex set (*rows*: its target rows of the
    run's IDs), as {table: polars DataFrame}, or None when nothing could be
    fitted.  *ctx* holds the run-level inputs (_Context)."""
    from src.channel_fdr import channel_specific_mask, tag_sites
    from src.ms1_cor_channels import compute_isotopes, get_other_channels, group_prec_im

    tag, silac, library, layout = ctx.mass_tag, ctx.silac, ctx.library, ctx.layout
    z = float(rows["z"].iloc[0])
    best = rows.loc[rows["coeff"].idxmax()]
    channels = get_other_channels((best["seq"], z), float(best["mz"]),
                                  [t for t in (tag, silac) if t is not None])
    if len(channels) < 2:
        # untagged (no tag site): searched once, no channels to compete
        return None
    prec_im = group_prec_im({"prec_im": rows["prec_im"].to_numpy()} if "prec_im" in rows else {})

    # Each channel: library entry, precursor isotopes, the windows they fall in
    chan_rows, lib_mz, lib_int, lib_col, lib_code, lib_chan_specific = [], [], [], [], [], []
    all_iso_mz = []
    for k, (seq, mz) in enumerate(channels):
        idx = library.key_to_idx.get((seq, z))
        prec_mz = float(library.prec_mz[idx]) if idx is not None else float(mz)
        isotopes = compute_isotopes(seq, prec_mz, z, MAX_PREC_ISOTOPES, [tag, silac])
        iso_mz = np.array([p.mz for p in isotopes], dtype=float)
        iso_ab = np.array([p.intensity for p in isotopes], dtype=float)
        keep = iso_ab >= MIN_REL_ABUNDANCE * iso_ab.max()
        iso_mz, iso_ab = iso_mz[keep], iso_ab[keep] / iso_ab.max()
        all_iso_mz.append(iso_mz)
        channel = _channel_label(seq, tag)
        chan_rows.append(dict(set_id=set_id, col=k, seq=seq, channel=channel,
                              silac_channel=_channel_label(seq, silac),
                              is_decoy_channel=channel is not None and channel == tag.decoy_channel,
                              prec_mz=prec_mz, in_library=idx is not None,
                              iso_mz=iso_mz.tolist(), iso_rel_abundance=iso_ab.tolist()))
        if idx is None:
            continue
        spectrum = library.get_spectrum(idx)
        codes = np.asarray(library.get_ordered_frag_codes(idx), dtype=np.int32)
        lib_mz.append(spectrum[:, 0].astype(float))
        lib_int.append(spectrum[:, 1].astype(float))
        lib_col.append(np.full(len(codes), k, dtype=np.int64))
        lib_code.append(codes)
        sites, n_tags, n_res = tag_sites(seq, tag.name)
        lib_chan_specific.append(channel_specific_mask(codes, n_res, sites[0], sites[-1]) if n_tags
                                 else np.zeros(len(codes), dtype=bool))
    if not lib_mz:
        return None
    windows, _ = layout.windows_holding(np.concatenate(all_iso_mz), prec_im, ctx.im_tol)
    if windows.size == 0:
        return None
    for c, iso_mz in zip(chan_rows, all_iso_mz):
        c["iso_window"] = layout.windows_holding(iso_mz, prec_im, ctx.im_tol)[1].tolist()

    K = len(channels)
    lib_mz, lib_int = np.concatenate(lib_mz), np.concatenate(lib_int)
    lib_col, lib_code = np.concatenate(lib_col), np.concatenate(lib_code)
    frag_row, M, row_lo, row_hi, row_mz = build_rows(lib_mz, lib_col, lib_int, K, ctx.tol)

    apex_scan, apex_rt, apex_source = _set_apex(rows, ctx.ms1_rt)
    apex_cycle = layout.nearest_cycle(int(windows[0]), apex_rt)
    cycles = [c for c in range(apex_cycle - CYCLE_RADIUS, apex_cycle + CYCLE_RADIUS + 1) if c >= 0]

    obs_frames, coeff_frames, stats, match_frames, used_scans = [], [], [], [], []
    for cycle in cycles:
        peak_mz, peak_int, peak_spec, peak_idx, spec_ids = [], [], [], [], []
        for w in windows:
            if cycle >= len(layout.scans[w]):
                continue
            i = int(layout.scans[w][cycle])
            spec = ctx.ms2scans[i]
            mz, intens = np.asarray(spec.mz, dtype=float), np.asarray(spec.intens, dtype=float)
            keep = np.ones(mz.size, dtype=bool)
            mob = getattr(spec, "mobility", None)
            if mob is not None and ctx.im_tol and np.isfinite(prec_im):
                keep = np.abs(np.asarray(mob, dtype=float) - prec_im) <= ctx.im_tol
            at = np.flatnonzero(keep)
            peak_mz.append(mz[at]); peak_int.append(intens[at]); peak_idx.append(at)
            peak_spec.append(np.full(at.size, layout.scan_num[i], dtype=np.int64))
            spec_ids.append(int(layout.scan_num[i]))
            used_scans.append(i)
        if not spec_ids:
            continue
        peak_mz, peak_int = np.concatenate(peak_mz), np.concatenate(peak_int)
        peak_spec, peak_idx = np.concatenate(peak_spec), np.concatenate(peak_idx)
        peak_row = assign_peaks(peak_mz, row_lo, row_hi)
        matched = peak_row >= 0
        # float even when nothing matched: bincount of nothing is int64
        y = np.bincount(peak_row[matched], weights=peak_int[matched], minlength=len(M)).astype(np.float64)
        n_peaks = np.bincount(peak_row[matched], minlength=len(M))

        c_nnls = fit_nnls(M, y)
        c_huber, weights = fit_huber(M, y)
        f_nnls, f_huber = M @ c_nnls, M @ c_huber
        obs_frames.append(pl.DataFrame({
            "set_id": np.full(len(M), set_id, dtype=np.int64), "cycle": np.full(len(M), cycle, dtype=np.int64),
            "row_id": np.arange(len(M), dtype=np.int64), "observed": y, "n_peaks": n_peaks.astype(np.int64),
            "fitted_nnls": f_nnls, "fitted_huber": f_huber, "huber_weight": weights}))
        coeff_frames.append(pl.DataFrame({
            "set_id": np.full(K, set_id, dtype=np.int64), "cycle": np.full(K, cycle, dtype=np.int64),
            "col": np.arange(K, dtype=np.int64), "channel": [c["channel"] for c in chan_rows],
            "is_decoy_channel": [c["is_decoy_channel"] for c in chan_rows],
            "coeff_nnls": c_nnls, "coeff_huber": c_huber}))
        match_frames.append(pl.DataFrame({
            "set_id": np.full(int(matched.sum()), set_id, dtype=np.int64),
            "cycle": np.full(int(matched.sum()), cycle, dtype=np.int64),
            "spec_id": peak_spec[matched], "peak_idx": peak_idx[matched].astype(np.int64),
            "row_id": peak_row[matched]}))
        q_nnls, q_huber = fit_quality(f_nnls, y), fit_quality(f_huber, y)
        stats.append(dict(set_id=set_id, cycle=cycle, spec_ids=spec_ids,
                          rt=float(np.mean([ctx.ms2scans[i].RT for i in used_scans[-len(spec_ids):]])),
                          n_rows=len(M), n_rows_observed=int((y > 0).sum()),
                          n_peaks=int(peak_mz.size), n_peaks_matched=int(matched.sum()),
                          intensity_total=float(peak_int.sum()), intensity_matched=float(peak_int[matched].sum()),
                          nnls_pearson=q_nnls[0], nnls_cosine=q_nnls[1], nnls_rss=q_nnls[2],
                          huber_pearson=q_huber[0], huber_cosine=q_huber[1], huber_rss=q_huber[2]))
    if not stats:
        return None

    first = rows.iloc[0]
    set_row = dict(set_id=set_id, file_name=str(first.get("file_name", "")), untag_prec=first["untag_prec"],
                   untag_seq=first["untag_seq"], z=z, protein=str(first.get("protein", "")),
                   PlexSet_Qvalue=float(first[ctx.qvalue_column]), n_channels=K, prec_im=prec_im,
                   apex_ms1_scan=apex_scan, apex_rt=apex_rt, apex_source=apex_source, apex_cycle=apex_cycle,
                   cycles=[s["cycle"] for s in stats], windows=windows.tolist(),
                   window_lo=layout.lo[windows].tolist(), window_hi=layout.hi[windows].tolist(),
                   mz_tol=ctx.tol, im_tol=ctx.im_tol)
    n_frag = lib_mz.size
    tables = {
        "sets": pl.DataFrame([set_row]),
        "channels": pl.DataFrame(chan_rows),
        "library": pl.DataFrame({
            "set_id": np.full(n_frag, set_id, dtype=np.int64), "col": lib_col, "frag_code": lib_code,
            "frag_iso": get_iso(lib_code).astype(np.int64), "lib_mz": lib_mz, "lib_int": lib_int,
            "channel_specific": np.concatenate(lib_chan_specific), "row_id": frag_row}),
        "rows": pl.DataFrame({
            "set_id": np.full(len(M), set_id, dtype=np.int64), "row_id": np.arange(len(M), dtype=np.int64),
            "row_mz": row_mz, "row_lo": row_lo, "row_hi": row_hi,
            "M": pl.Series([r for r in M], dtype=pl.List(pl.Float64))}),
        "observed": pl.concat(obs_frames),
        "coeffs": pl.concat(coeff_frames),
        "fit_stats": pl.DataFrame(stats),
        "peak_matches": pl.concat(match_frames),
    }
    tables.update(_main_search_tables(set_id, first["untag_prec"], used_scans, ctx))
    return tables, set(used_scans)


def _main_search_tables(set_id, untag_prec, used_scans, ctx):
    """The main search's coefficients in the set's scans: the set's own
    channels' (main_search_coeffs), and the N_INTERFERERS other plex sets with
    the largest coefficient there (interferers)."""
    sc = ctx.scan_coeffs
    if sc is None:
        return {}
    spec_ids = np.unique(ctx.layout.scan_num[np.asarray(used_scans, dtype=np.int64)])
    lo = np.searchsorted(sc["spec_id"], spec_ids, side="left")
    hi = np.searchsorted(sc["spec_id"], spec_ids, side="right")
    take = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if spec_ids.size else np.zeros(0, int)
    own_code = ctx.untag_code.get(untag_prec, -1)
    own = take[sc["untag"][take] == own_code]
    other = take[sc["untag"][take] != own_code]
    cycle_of = [ctx.layout.by_scan_num.get(int(s), (-1, -1))[1] for s in sc["spec_id"][own]]
    out = {"main_search_coeffs": pl.DataFrame({
        "set_id": np.full(own.size, set_id, dtype=np.int64), "seq": sc["seq"][own].astype(str),
        "spec_id": sc["spec_id"][own], "cycle": np.asarray(cycle_of, dtype=np.int64), "coeff": sc["coeff"][own]})}
    # Each other set's largest coefficient, largest first
    order = other[np.argsort(-sc["coeff"][other], kind="stable")]
    _, first = np.unique(sc["untag"][order], return_index=True)
    top = order[np.sort(first)][:N_INTERFERERS]
    out["interferers"] = pl.DataFrame({
        "set_id": np.full(top.size, set_id, dtype=np.int64), "rank": np.arange(1, top.size + 1, dtype=np.int64),
        "untag_prec": ctx.untag_names[sc["untag"][top]].astype(str), "seq": sc["seq"][top].astype(str),
        "z": sc["z"][top], "coeff": sc["coeff"][top], "spec_id": sc["spec_id"][top],
        "cycle": np.asarray([ctx.layout.by_scan_num.get(int(s), (-1, -1))[1] for s in sc["spec_id"][top]],
                            dtype=np.int64)})
    return out


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

class _Context:
    """The run-level inputs fit_set reads."""


def _scan_coeff_arrays(scan_coeffs, ids):
    """The main search's per-scan coefficients (*scan_coeffs*: seq, z, coeff,
    spec_id; target rows) as numpy arrays sorted by scan, each row's plex set
    as a code into the returned names."""
    if scan_coeffs is None or not isinstance(scan_coeffs, pl.DataFrame) or scan_coeffs.height == 0:
        return None, {}, np.zeros(0, dtype=object)
    names = (pl.from_pandas(ids[["seq", "z", "untag_prec"]].drop_duplicates(["seq", "z"]))
             .with_columns(pl.col("z").cast(pl.Float64)))
    d = (scan_coeffs.select(["seq", "z", "coeff", "spec_id"])
         .with_columns(pl.col("z").cast(pl.Float64), pl.col("spec_id").cast(pl.Int64))
         .join(names, on=["seq", "z"], how="left")
         .sort("spec_id"))
    untag_names, codes = np.unique(d["untag_prec"].fill_null("").to_numpy().astype(str), return_inverse=True)
    arrays = {"spec_id": d["spec_id"].to_numpy(), "coeff": d["coeff"].to_numpy().astype(float),
              "seq": d["seq"].to_numpy(), "z": d["z"].to_numpy(), "untag": codes.astype(np.int64)}
    return arrays, {n: i for i, n in enumerate(untag_names)}, untag_names


class _Writers:
    """One parquet file per table, written a batch of sets at a time."""

    def __init__(self, folder):
        self.folder, self.writers, self.pending = folder, {}, {}

    def add(self, tables):
        for name, frame in tables.items():
            self.pending.setdefault(name, []).append(frame)

    def flush(self):
        for name, frames in self.pending.items():
            if not frames:
                continue
            frame = pl.concat(frames, how="diagonal_relaxed")
            if name == "library":
                # one decode per distinct fragment identity of the batch
                uniq, inv = np.unique(frame["frag_code"].to_numpy(), return_inverse=True)
                frame = frame.with_columns(pl.Series("frag_name", decode_frag_names(uniq.astype(np.int32))[inv]
                                                     .astype(str)))
            table = frame.to_arrow()
            writer = self.writers.get(name)
            if writer is None:
                writer = self.writers[name] = pq.ParquetWriter(os.path.join(self.folder, f"{name}.parquet"),
                                                               table.schema, compression="zstd")
            elif table.schema != writer.schema:
                table = table.cast(writer.schema)
            writer.write_table(table)
        self.pending = {}

    def close(self):
        self.flush()
        for writer in self.writers.values():
            writer.close()


def _write_scan_peaks(ms2scans, used, layout, folder):
    """Every peak of the scans in *used* (indices into ms2scans), once each."""
    path = os.path.join(folder, "scan_peaks.parquet")
    writer = None
    used = sorted(used)
    for b in range(0, len(used), 500):
        frames = []
        for i in used[b:b + 500]:
            s = ms2scans[i]
            n = len(s.mz)
            data = {"spec_id": np.full(n, layout.scan_num[i], dtype=np.int64),
                    "peak_idx": np.arange(n, dtype=np.int64),
                    "mz": np.asarray(s.mz, dtype=float), "intensity": np.asarray(s.intens, dtype=float)}
            if getattr(s, "mobility", None) is not None:
                data["mobility"] = np.asarray(s.mobility, dtype=float)
            frames.append(pl.DataFrame(data))
        table = pl.concat(frames, how="diagonal_relaxed").to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(path, table.schema, compression="zstd")
        writer.write_table(table.cast(writer.schema))
    if writer is not None:
        writer.close()


def run_ms2_set_fit(ids, scan_coeffs, spectra, library, mass_tag, SILAC, results_folder, fdr_threshold,
                    im_tol=0.0, workers=None):
    """The combined-scan MS2 fit of every target plex set passing the run's
    FDR (its set q-value below *fdr_threshold*), into
    <results_folder>/OUTPUT_FOLDER.  *ids* is the run's IDs after MS1 quant
    (pandas), *scan_coeffs* the main search's per-scan coefficients of its
    target rows (polars: seq, z, coeff, spec_id).  Only for a mass tag, and not
    on timeplex."""
    from src.fdr_analysis import set_qvalue_column
    if mass_tag is None or spectra is None or library is None:
        return
    if config.args.timeplex:
        logger.warning("MS2 set fit: not written for timeplex; skipped")
        return
    logger.info("")
    logger.info("MS2 set fit on combined cycle scans (only_ms2_fit)")
    qcol = set_qvalue_column(ids)
    sets = ids[(~ids["is_decoy"].astype(bool)) & (ids[qcol] < fdr_threshold)]
    if sets.empty:
        logger.warning("MS2 set fit: no plex set passed the FDR")
        return
    folder = os.path.join(results_folder, OUTPUT_FOLDER)
    os.makedirs(folder, exist_ok=True)

    ctx = _Context()
    ctx.mass_tag, ctx.silac, ctx.library = mass_tag, SILAC, library
    ctx.ms2scans = spectra.ms2scans
    ctx.layout = ScanLayout(spectra.ms2scans)
    ctx.ms1_rt = {int(s.scan_num): float(s.RT) for s in spectra.ms1scans}
    ctx.tol = float(config.args.ppm) * 1e-6
    ctx.im_tol = float(im_tol or 0.0)
    ctx.qvalue_column = qcol
    ctx.scan_coeffs, ctx.untag_code, ctx.untag_names = _scan_coeff_arrays(scan_coeffs, ids)

    groups = list(sets.groupby("untag_prec", sort=True))
    logger.info(f"{len(groups)} plex sets, {len(ctx.layout.lo)} isolation windows")
    writers = _Writers(folder)
    used = set()
    n_fitted = 0
    workers = max(1, int(workers or config.args.threads))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool, tqdm.tqdm(total=len(groups)) as bar:
            for b in range(0, len(groups), _SETS_PER_FLUSH):
                batch = groups[b:b + _SETS_PER_FLUSH]
                results = pool.map(lambda item: fit_set(item[0], item[1][1], ctx),
                                   [(b + i, g) for i, g in enumerate(batch)])
                for result in results:
                    bar.update(1)
                    if result is None:
                        continue
                    tables, scans = result
                    writers.add(tables)
                    used |= scans
                    n_fitted += 1
                writers.flush()
                if config.ran_from_GUI:
                    logger.info(f"Fitting - {min(100, int(100 * (b + len(batch)) / len(groups)))}%")
    finally:
        writers.close()
    logger.info(f"Writing the peaks of {len(used)} scans")
    _write_scan_peaks(spectra.ms2scans, used, ctx.layout, folder)
    logger.info(f"MS2 set fit: {n_fitted} of {len(groups)} sets fitted, {len(used)} scans, "
                f"written to {os.path.abspath(folder)}")
