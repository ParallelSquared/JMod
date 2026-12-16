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

"""Isolated-scan MS2 quant: each precursor-channel measured from its fragment
ions, each in the MS2 scans that can have made it.

A plex set's channels share most fragments; only a channel-specific ion (one
spanning a tag site: fdr_channel.channel_specific_mask) has a different m/z in
each channel, so those are the fragments used.  With one channel (label free,
or a peptide the tag does not label) there is nothing to tell apart, and every
fragment is used.

With narrow windows a set's channels are isolated in different windows, so one
DIA cycle's scans of the set's windows (each window holding a precursor isotope
of any channel, the decoy channel's included: of M+0 to M+11, those at least 5%
of the most abundant) are read together -- but a fragment is counted only from the
scans that can have made it.  A fragment of channel c at isotope j comes from
c's precursor isotopes k >= j (a fragment carries at most its precursor's extra
neutrons), so only from the scans whose window holds one of those; the rest of
its row's signal there is some other ion's.

Rows: the fragments used (with their isotopes, under --iso), those within the
MS2 tolerance of each other merged into one row (with tags 2 Da apart a
channel's M+2 can share a row with the next channel's monoisotope).  A row's
observed value is the sum of its isolated scans' peaks within tolerance.  At the
cycle of the MS1 voted apex, NNLS:
  the channel-specific fit   every row, the design every channel's fragments
  each ion on its own        its rows, the design its fragments only (another
                             ion's signal in a shared row stays in the observed)
Into the run's IDs, per precursor-channel (QUANT_COLUMNS; null if not fitted):
  MS2_median_fragment_intensity   the median over the ions of each one's
                                  coefficient (an ion with no library fragment
                                  in the channel left out)
  MS2_channel_specific_fit        the channel-specific fit's coefficient
With --write_ms2_quant_fits, ms2_quant_fits writes every fit, around the apex
too, to a file for developing the quant; with --prepare_for_JPrism,
jprism_outputs writes what JPrism needs besides (quantify_ms2's *recorders*).
"""

import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tqdm
from scipy import optimize

from src import config
from src.utils.frag_encoding import _ISO_MASK, _ISO_SHIFT, get_iso
from src.utils.logger import logger

QUANT_COLUMNS = ["MS2_median_fragment_intensity", "MS2_channel_specific_fit"]
PREC_ISOTOPES = 12            # precursor isotopes computed (M+0 to M+11)
MIN_ISOTOPE_ABUNDANCE = 0.05  # kept: at least this fraction of the most abundant


# ---------------------------------------------------------------------------
# The run's DIA layout
# ---------------------------------------------------------------------------

class ScanLayout:
    """Every MS2 scan's isolation window and DIA cycle.

    A window is its m/z range and, on ion-mobility data, its IM band; the k-th
    scan of a window (by scan number) is its cycle k, as fdr_channel.ms2_cycles
    counts them.  lo / hi / im_lo / im_hi: each window's bounds (NaN IM bounds
    without ion mobility); scans[w]: window w's scan indices (into ms2scans) by
    cycle; rt[w]: their retention times.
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
        self.lo, self.hi, self.im_lo, self.im_hi = bounds.reshape(-1, 4).T
        scan_num = np.array([s.scan_num for s in ms2scans], dtype=np.int64)
        order = np.argsort(scan_num, kind="stable")
        self.scans = [order[window_of[order] == w] for w in range(len(keys))]
        self.rt = [np.array([ms2scans[i].RT for i in idx], dtype=float) for idx in self.scans]

    def holding(self, mzs, prec_im=np.nan, im_tol=0.0):
        """mzs x windows: whether each window's m/z range holds each m/z (and,
        where windows have an IM band and *prec_im* is known, its band holds
        prec_im within im_tol)."""
        mzs = np.asarray(mzs, dtype=float)
        inside = (mzs[:, None] >= self.lo[None, :]) & (mzs[:, None] <= self.hi[None, :])
        has_band = np.isfinite(self.im_lo)
        if np.isfinite(prec_im) and has_band.any():
            inside &= (~has_band | ((prec_im >= self.im_lo - im_tol) & (prec_im <= self.im_hi + im_tol)))[None, :]
        return inside

    def nearest_cycle(self, window, rt):
        """Window *window*'s cycle nearest *rt*."""
        return int(np.argmin(np.abs(self.rt[window] - rt)))


# ---------------------------------------------------------------------------
# Rows and fits
# ---------------------------------------------------------------------------

def build_rows(mz, col, intensity, n_cols, tol):
    """The fit's rows from library fragments (*mz*, the column *col* each belongs
    to, its *intensity*): fragments within *tol* (relative) of the previous one,
    in m/z order, share a row.

    Returns (each fragment's row, the matrix: rows x n_cols, summing a column's
    fragments in one row, each row's lowest and highest m/z within tolerance of
    a member).  Rows are in m/z order and disjoint, so their bounds increase
    together.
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
    return row, M, lo, hi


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


def nnls(A, y):
    """NNLS of *y* on *A*'s columns (zeros when there is nothing to fit)."""
    if A.size == 0 or not np.any(y > 0):
        return np.zeros(A.shape[1])
    return optimize.nnls(A, y)[0]


def ion_code(codes):
    """Each fragment code with its isotope cleared: one code per ion."""
    return np.asarray(codes, dtype=np.int32) & np.int32(~(_ISO_MASK << _ISO_SHIFT))


class SetDesign:
    """One plex set's fit, everything that does not change from cycle to cycle.

    seqs: the fit's columns (every channel of the tag, the decoy channel's
    included; one for a precursor with one channel); windows: the set's windows
    (ScanLayout's); row_lo / row_hi: its rows' m/z ranges; M: rows x columns,
    the fragments used; row_windows: rows x windows, whether a window's scans
    can make a row; ions: [(the ion's rows, its design: those rows x columns)];
    ion_codes: each ion's code (ion_code's); frag_mz / frag_int / frag_code /
    frag_col / frag_row: each fragment used's library m/z, intensity, code,
    column and row; prec_im: the set's IM (NaN without)."""
    __slots__ = ("seqs", "windows", "row_lo", "row_hi", "M", "row_windows", "ions", "ion_codes",
                 "frag_mz", "frag_int", "frag_code", "frag_col", "frag_row", "prec_im")


def set_design(rows, ctx):
    """The plex set's SetDesign from its target rows of the run's IDs (*rows*),
    or None: no fragment to use in the library, or no window holding its
    precursor."""
    from src.fdr.fdr_channel import channel_specific_mask, tag_sites
    from src.quant.ms1_cor_channels import compute_isotopes, get_other_channels, group_prec_im

    tag, library, layout = ctx.mass_tag, ctx.library, ctx.layout
    z = float(rows["z"].iloc[0])
    best = rows.loc[rows["coeff"].idxmax()]
    channels = get_other_channels((best["seq"], z), float(best["mz"]), [tag] if tag is not None else [])
    d = SetDesign()
    d.prec_im = group_prec_im({"prec_im": rows["prec_im"].to_numpy()} if "prec_im" in rows else {})
    K = len(channels)
    holds, frag_mz, frag_int, frag_code, frag_col = [], [], [], [], []
    for k, (seq, mz) in enumerate(channels):
        idx = library.key_to_idx.get((seq, z))
        prec_mz = float(library.prec_mz[idx]) if idx is not None else float(mz)
        # For now: M+0 to M+11, those under 5% of the most abundant dropped
        iso = compute_isotopes(seq, prec_mz, z, PREC_ISOTOPES, [tag])
        ab = np.array([p.intensity for p in iso], dtype=float)
        # isotopes x windows: the windows holding each (isotope i at row i, a
        # dropped isotope's row all False)
        h = layout.holding(np.array([p.mz for p in iso]), d.prec_im, ctx.im_tol)
        h[ab < MIN_ISOTOPE_ABUNDANCE * ab.max()] = False
        holds.append(h)
        if idx is None:
            continue
        codes = np.asarray(library.get_ordered_frag_codes(idx), dtype=np.int32)
        used = np.ones(codes.size, dtype=bool)
        if K > 1:
            sites, _, n_res = tag_sites(seq, tag.name)
            used = channel_specific_mask(codes, n_res, sites[0], sites[-1])
        spectrum = library.get_spectrum(idx)
        frag_mz.append(spectrum[used, 0].astype(float))
        frag_int.append(spectrum[used, 1].astype(float))
        frag_code.append(codes[used])
        frag_col.append(np.full(int(used.sum()), k, dtype=np.int64))
    windows = np.flatnonzero(np.any([h.any(axis=0) for h in holds], axis=0))
    if windows.size == 0 or sum(m.size for m in frag_mz) == 0:
        return None
    frag_mz, frag_int = np.concatenate(frag_mz), np.concatenate(frag_int)
    frag_code, frag_col = np.concatenate(frag_code), np.concatenate(frag_col)
    row, d.M, d.row_lo, d.row_hi = build_rows(frag_mz, frag_col, frag_int, K, ctx.tol)

    # A fragment of channel k at isotope j: from k's precursor isotopes >= j
    d.row_windows = np.zeros((len(d.M), windows.size), dtype=bool)
    frag_iso = get_iso(frag_code)
    for k, j in set(zip(frag_col.tolist(), frag_iso.tolist())):
        can = holds[k][j:, windows].any(axis=0)
        f = (frag_col == k) & (frag_iso == j)
        d.row_windows[row[f]] |= can

    d.ions, d.ion_codes = [], []
    codes = ion_code(frag_code)
    for u in np.unique(codes):
        f = codes == u
        rows_u = np.unique(row[f])
        A = np.zeros((rows_u.size, K))
        np.add.at(A, (np.searchsorted(rows_u, row[f]), frag_col[f]), frag_int[f])
        d.ions.append((rows_u, A))
        d.ion_codes.append(int(u))
    d.frag_mz, d.frag_int, d.frag_code, d.frag_col, d.frag_row = frag_mz, frag_int, frag_code, frag_col, row
    d.windows = windows
    d.seqs = [seq for seq, _ in channels]
    return d


def observed(d, cycle, ctx):
    """Each row's observed value at *cycle*: its peaks summed over the scans that
    can make it; None when the set's windows have no scan at that cycle."""
    y = np.zeros(len(d.M))
    seen = False
    for wi, w in enumerate(d.windows):
        if cycle < 0 or cycle >= len(ctx.layout.scans[w]):
            continue
        seen = True
        spec = ctx.ms2scans[int(ctx.layout.scans[w][cycle])]
        mz, intens = np.asarray(spec.mz, dtype=float), np.asarray(spec.intens, dtype=float)
        mob = getattr(spec, "mobility", None)
        if mob is not None and ctx.im_tol and np.isfinite(d.prec_im):
            keep = np.abs(np.asarray(mob, dtype=float) - d.prec_im) <= ctx.im_tol
            mz, intens = mz[keep], intens[keep]
        row = assign_peaks(mz, d.row_lo, d.row_hi)
        hit = row >= 0
        hit[hit] = d.row_windows[row[hit], wi]
        y += np.bincount(row[hit], weights=intens[hit], minlength=len(y))
    return y if seen else None


def apex_rt(rows, ms1_rt):
    """The set's apex RT: MS1 quant's voted apex (the centre of its fit window,
    as its _channel_outputs takes it), else the main search's best channel's."""
    for spec in rows["plexfittrace_spec_all"] if "plexfittrace_spec_all" in rows else []:
        if spec is not None and hasattr(spec, "__len__") and len(spec):
            scan = int(spec[len(spec) // 2])
            if scan in ms1_rt:
                return ms1_rt[scan]
    best = rows.loc[rows["coeff"].idxmax()]
    return ms1_rt.get(int(best["Ms1_spec_id"]), float(best["rt"]))


def fit_cycle(d, y):
    """The set's fits at one cycle (*y*: observed's): (the channel-specific
    fit's coefficients, each ion's: ions x columns)."""
    return nnls(d.M, y), np.array([nnls(A, y[r]) for r, A in d.ions])


def quantify_set(rows, ctx):
    """One plex set (*rows*: its target rows of the run's IDs), fitted at the
    cycle of the MS1 voted apex.

    Returns ({(seq, z): (MS2_median_fragment_intensity,
    MS2_channel_specific_fit)} per channel; the SetDesign; the apex cycle; the
    apex fit: (y, channel-specific coefficients, each ion's)), or None when it
    cannot be fitted."""
    d = set_design(rows, ctx)
    if d is None:
        return None
    apex = ctx.layout.nearest_cycle(int(d.windows[0]), apex_rt(rows, ctx.ms1_rt))
    y = observed(d, apex, ctx)
    if y is None:
        return None
    cs, per_ion = fit_cycle(d, y)
    # each ion counts only in the channels it has library fragments in
    in_channel = np.array([A.any(axis=0) for _, A in d.ions])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # a channel no ion covers: NaN
        median = np.nanmedian(np.where(in_channel, per_ion, np.nan), axis=0)
    z = float(rows["z"].iloc[0])
    values = {(s, z): (float(m), float(c)) for s, m, c in zip(d.seqs, median, cs)}
    return values, d, apex, (y, cs, per_ion)


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

class _Context:
    """The run-level inputs quantify_set reads."""


def quantify_ms2(ids, spectra, library, mass_tag, SILAC, fdr_threshold, im_tol=0.0, workers=None,
                 recorders=()):
    """*ids* (the run's IDs after MS1 quant, pandas) with QUANT_COLUMNS: every
    target plex set passing the run's FDR (Qvalue below *fdr_threshold*) fitted
    (quantify_set), its rows given their channel's values, every other row null.
    *recorders* (ms2_quant_fits.QuantFits, jprism_outputs.JPrismTables): each
    given each fitted set in the workers (fit_set: rows, SetDesign, apex cycle,
    apex fit, context; returns what to keep), what it keeps in the main thread
    (add), then written (write); each one's time logged against the whole
    quant's, under its name.
    *ids* unchanged without spectra or a library, and on timeplex and SILAC runs."""
    if spectra is None or library is None:
        return ids
    # TODO: timeplex -- the time channels are separate injections, so a plex set is
    # one per time channel, with its own scans; not handled yet
    if config.args.timeplex:
        logger.warning("MS2 quant: not written for timeplex yet; skipped")
        return ids
    # TODO: SILAC -- its channels need their own channel-specific fragments (those
    # carrying the label), with the mass tag's when both are used; to come with
    # the rework of how several labels make a plex set
    if SILAC is not None:
        logger.warning("MS2 quant: not written for SILAC yet; skipped")
        return ids
    logger.info("")
    logger.info("Isolated-scan MS2 quant")
    start = time.perf_counter()
    out = ids.copy()
    for c in QUANT_COLUMNS:
        out[c] = np.nan
    sets = ids[(~ids["is_decoy"].astype(bool)) & (ids["Qvalue"] < fdr_threshold)]
    if sets.empty:
        logger.warning("MS2 quant: no precursor passed the FDR")
        for r in recorders:
            r.write()
        return out

    ctx = _Context()
    ctx.mass_tag, ctx.library = mass_tag, library
    ctx.ms2scans = spectra.ms2scans
    ctx.layout = ScanLayout(spectra.ms2scans)
    ctx.ms1_rt = {int(s.scan_num): float(s.RT) for s in spectra.ms1scans}
    ctx.tol = float(config.args.ppm) * 1e-6
    ctx.im_tol = float(im_tol or 0.0)

    groups = [g for _, g in sets.groupby("untag_prec", sort=True)]

    def run(g):
        """quantify_set, then each recorder's fit_set, each one's time."""
        t0 = time.perf_counter()
        result = quantify_set(g, ctx)
        times = [time.perf_counter() - t0]
        kept = []
        for r in recorders:
            t0 = time.perf_counter()
            kept.append(r.fit_set(g, *result[1:], ctx) if result is not None else None)
            times.append(time.perf_counter() - t0)
        return result, kept, times

    values = {}
    n_fitted = 0
    thread_time = np.zeros(1 + len(recorders))        # the quant's, then each recorder's
    workers = max(1, int(workers or config.args.threads))
    fit_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool, tqdm.tqdm(total=len(groups)) as bar:
        for done, (result, kept, times) in enumerate(pool.map(run, groups), start=1):
            bar.update(1)
            thread_time += times
            if result is not None:
                values.update(result[0])
                n_fitted += 1
                for r, k in zip(recorders, kept):
                    r.add(k)
            if config.ran_from_GUI and done % 2000 == 0:
                logger.info(f"Fitting - {int(100 * done / len(groups))}%")
    fit_wall = time.perf_counter() - fit_start

    found = [values.get((s, float(z)), (np.nan, np.nan)) for s, z in zip(out["seq"], out["z"])]
    out[QUANT_COLUMNS[0]] = [m for m, _ in found]
    out[QUANT_COLUMNS[1]] = [c for _, c in found]
    logger.info(f"MS2 quant: {n_fitted} of {len(groups)} plex sets fitted")
    # each recorder: its share of the fitting time (the threads' time split
    # between the quant and the recorders), and its write
    spent = []
    for i, r in enumerate(recorders, start=1):
        t0 = time.perf_counter()
        r.write()
        spent.append(fit_wall * thread_time[i] / max(thread_time.sum(), 1e-12) + time.perf_counter() - t0)
    extra = ", ".join(f"{r.name} {t:.1f} s" for r, t in zip(recorders, spent))
    logger.info(f"MS2 quant took {time.perf_counter() - start:.1f} s" + (f": {extra}" if extra else ""))
    return out
