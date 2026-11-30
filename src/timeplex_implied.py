"""
MS1/MS2 evidence measured at a chosen retention time, for two scoring-feature groups.

1. ``--ms1_apex_features`` (any mode): MS1 evidence at the row's OWN apex, for every row (decoys included). The
   production scorer has no MS1 evidence at all (iso_cor / ms1_cor / MS1_Int are dropped or absent at scoring time;
   --no_ms1_req only gates candidate creation on an MS1 peak), so the MS1 elution peak and its co-elution with the
   fragments are new information.
     xo_ms1_prom   log2 (MS1 M0 within +-0.06 min of the apex / median of the 0.15-0.30 min flanks)
     xo_ms1_corr   MS1 M0 trace vs the top-8 library-fragment projection, within +-0.15 min

2. ``--implied_rt_features`` (timePlex; use with --tP_decoy_channel): the row's own channel measured at the
   SIBLING-IMPLIED RT. A precursor's RT residual (observed - predicted) is shared by its time channels: between two
   confident channels it differs by ~0.06 min (robust SD) vs ~0.13 min for the library prediction (JD0483), so the
   precursor's confident other channels say where it must elute here, twice as precisely as the RT model -- even
   when the row's own MS2 apex landed on something else. Siblings contribute only a retention time, never an
   abundance, so differentially abundant precursors are not penalised.
     xt_drt, xt_drt_abs   own rt_error - median rt_error of the confident sibling channels
     xt_imp_prom / _cos / _nfrag / _corr / _apexoff   MS2 top-8 library projection at the implied RT
     xt_imp_ms1_prom / xt_imp_ms1_corr                MS1 as above, at the implied RT
   Siblings come from the first scoring pass (Qvalue < 1%): real rows see the confident rows of the precursor
   (targets targets, decoys decoys) in their OTHER real time channels; a tP_decoy row sees the confident ones among
   the real channels it imitates (all but the weakest by first-pass score, as ``tP_decoy.sibling_scores``).

3. ``--ms1_isotope_features`` (on with either group above; --no_ms1_isotope_features turns it off): the MS1 isotope
   envelope at the same place, i.e. at the row's own apex (xo_iso_*) and at the sibling-implied RT (xt_imp_iso_*).
     *_iso_corr     mean correlation of the M+1 and M+2 traces with the M0 trace, within +-0.15 min
     *_iso_r1_err   |log2 (observed M+1 / M0 in the M0 apex scan / averagine expectation)|
     *_iso_any      1 when M+1 or M+2 is present in the M0 apex scan, else 0
     *_iso_m1       log2 (M-1 / M0) there when a peak one neutron LIGHTER exists (the candidate M0 is then an
                    isotope of something else); -9 when M0 is present and nothing lighter is
   None of them reports the M0 level itself (abundances are not evidence). Offline on top of the groups above:
   JD0483 155,833 -> 157,068 IDs (+0.8%), tP_decoy rate 2.70 -> 2.53%, Human-only-channel yeast 1,277 -> 1,262;
   JD0434 123,957 -> 124,873 (+0.7%), yeast ratio medians unchanged. About 30 s per timePlex search.

Offline (JD0483, tP_decoy+sibling base 148,924 IDs @1%, Arabidopsis FDP 0.44%): own-apex MS1 154,310 (0.41%); both
groups 155,833 (0.38%), true-1% IDs 165,204 -> 173,290; tP_decoy rate and Human-only-channel yeast unchanged. The MS2
part of the implied-RT group alone is null (+0.1%); its value is MS1 at the implied RT.
Rows without a measurement get sentinels (the scorer zero-fills NaN, so explicit values).

TIME WINDOWS (``--feature_rt_windows``, default 'auto'). The minutes quoted above (+-0.06 centre, 0.15-0.30 flanks,
+-0.15 profile) are the 'fixed' windows, used in every run before 11/29/2026; they suit ~0.1 min wide peaks and are about three
times too wide for a single-cell run whose peaks are 0.03 min wide. With 'auto' each run uses, per time channel,
  * its median chromatographic peak FWHM from the first search (RunState.peak_fwhm_by_channel: the width that also
    sets the RT tolerance, measured on the elution profiles of first-search identifications),
  * its scan interval (MS2 per isolation window, and MS1), and
  * for the implied-RT features, the robust SD of own-minus-sibling RT error among its first-pass-confident rows,
and sets centre = +-max(0.6 FWHM, that SD, 1 scan), flanks = 1.5-3 FWHM (at least 3 scans a side), profile =
+-1.5 FWHM (time_windows). tP_decoy rows use the run-wide values. The log states what was used. On JD0483 this
reproduces the fixed windows (peak FWHM ~0.10 min, SD 0.054-0.059 min).

The width is NOT measured on the candidate rows when the first search gave one. Before scoring nothing says which
rows are real, and in a crowded multiplexed run most high-coefficient rows are not: the fragment traces of the top
fifth of target rows of single-cell run D1_D2_D3 (9 tags x 3 time channels) read 0.009-0.011 min, those of its
first-pass identifications 0.021-0.022 min, the first search 0.030-0.039 min (on JD0483 all three agree at ~0.10).
Only without a first-search width (peak_fwhm=None) is it measured on the calibration rows (_peak_widths), with a
warning; fewer than 50 measurable peaks then give the fixed windows. For the implied-RT features, whose calibration
rows are first-pass identifications, the log also states the width their fragment traces read, as a cross-check.
"""
import multiprocessing as mp

import numpy as np
import pandas as pd

try:
    from src.logger import logger
except Exception:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

K_FRAG = 8
# Time windows (minutes) of every measurement below: centre, flank start, flank end, profile.
# FIXED_WINDOWS are the values used in every run before 11/29/2026, picked on one benchmark run whose peaks are ~0.1 min wide
# (--feature_rt_windows fixed). By default ('auto') each run sets its own. The windows are defined in units of the
# chromatographic peak width (FWHM) the run shows in each time channel:
#   centre   +-0.6 FWHM   the top of a peak (a Gaussian is above ~1/e of its apex there)
#   flanks   1.5-3 FWHM   outside the peak (a Gaussian has fallen to 0.2% of its apex at 1.5 FWHM)
#   profile  +-1.5 FWHM   the whole peak, for the co-elution correlations
# with floors in scan intervals, so that every window holds enough scans, and, for the features measured at the
# sibling-implied RT, a centre at least as wide as the measured spread of own-minus-sibling RT error (how well the
# siblings place the peak). A 0.1 min FWHM gives the fixed values. See time_windows() and _windows().
W_C, W_F0, W_F1, W_P = 0.06, 0.15, 0.30, 0.15
FIXED_WINDOWS = (W_C, W_F0, W_F1, W_P)
M_C, M_F0, M_F1, M_P = 0.6, 1.5, 3.0, 1.5        # window edges in peak FWHMs
N_C, N_GAP, N_F, N_P = 1.0, 1.0, 3.0, 1.5        # floors in scan intervals
MIN_WIDTH_PEAKS = 50                              # measured peaks a time channel needs for its own width / spread
MAX_WIDTH_ROWS = 2000                             # calibration rows measured per time channel
WIDTH_HALF_SCANS = 15                             # scans read either side of an apex for its width
IMPLIED_SENTINELS = {"xt_drt": 9.0, "xt_drt_abs": 9.0, "xt_imp_prom": -10.0, "xt_imp_cos": -1.0,
                     "xt_imp_nfrag": -1.0, "xt_imp_corr": -2.0, "xt_imp_apexoff": 9.0, "xt_imp_ms1_prom": -10.0,
                     "xt_imp_ms1_corr": -2.0}
APEX_SENTINELS = {"xo_ms1_prom": -10.0, "xo_ms1_corr": -2.0}
IMPLIED_RT_FEATURES = tuple(IMPLIED_SENTINELS)
MS1_APEX_FEATURES = tuple(APEX_SENTINELS)
# --ms1_isotope_features: MS1 isotope envelope, measured as xt_imp_iso_* and reported as xo_iso_* at the own apex
ISO_SENTINELS = {"iso_corr": -2.0, "iso_r1_err": 9.0, "iso_any": -1.0, "iso_m1": 30.0}
IMPLIED_ISO_FEATURES = tuple("xt_imp_" + k for k in ISO_SENTINELS)
APEX_ISO_FEATURES = tuple("xo_" + k for k in ISO_SENTINELS)
NEUTRON, PROTON = 1.003355, 1.007276
AVERAGINE_M1_PER_DA = 0.000549      # expected M+1 / M0 per Da of neutral peptide mass

_G = {}   # worker context (set before forking)


class FragStore:
    """Per-row library fragment arrays without per-row Python objects: one flat float64 array + offsets, and a
    frame-row -> list-row indirection. ``store[i]`` is a view (9-plex frames have millions of rows)."""

    def __init__(self, flat, offs, pos):
        self.flat, self.offs, self.pos = flat, offs, pos

    def __getitem__(self, i):
        p = self.pos[i]
        if p < 0:
            return self.flat[:0]
        return self.flat[self.offs[p]:self.offs[p + 1]]

    def __len__(self):
        return len(self.pos)

    @classmethod
    def from_polars(cls, list_frame, col, frame_idx, codes_col=None):
        """``list_frame``: polars frame with ``__fdc_idx`` and list column ``col``; ``frame_idx``: the frame's
        ``__fdc_idx`` values in row order.

        ``codes_col``: the list column of packed fragment codes, parallel to ``col``.  With it, the peaks a
        --split_win fit predicted in the window above (ms2_unique_quant.WINDOW_ABOVE_FLAG) are left out: the
        features built on these lists read the precursor's own window, where such a peak is its own-window
        twin again (same fragment, same m/z)."""
        import pyarrow as pa

        def _flat(name):
            a = list_frame[name].to_arrow()
            if isinstance(a, pa.ChunkedArray):
                a = a.combine_chunks()
            return (a.flatten().to_numpy(zero_copy_only=False),
                    a.value_lengths().fill_null(0).to_numpy(zero_copy_only=False))

        flat, lens = _flat(col)
        flat = flat.astype(np.float64)
        if codes_col is not None and codes_col in list_frame.columns:
            from src.ms2_unique_quant import WINDOW_ABOVE_FLAG
            codes, code_lens = _flat(codes_col)
            if len(codes) == len(flat) and np.array_equal(code_lens, lens):
                own = (codes.astype(np.int64) & WINDOW_ABOVE_FLAG) == 0
                if not own.all():
                    ends = np.cumsum(lens).astype(np.int64)
                    kept = np.concatenate([[0], np.cumsum(own)])
                    lens = kept[ends] - kept[ends - lens]
                    flat = flat[own]
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        idx = list_frame["__fdc_idx"].to_numpy()
        lut = np.full(int(max(idx.max(), np.max(frame_idx))) + 1, -1, dtype=np.int64)
        lut[idx] = np.arange(len(idx))
        return cls(flat, offs, lut[np.asarray(frame_idx, dtype=np.int64)])

    @classmethod
    def from_lists(cls, lists):
        lens = np.array([len(x) if x is not None else 0 for x in lists], dtype=np.int64)
        flat = np.concatenate([np.asarray(x, dtype=np.float64) for x in lists if x is not None and len(x)]) \
            if lens.sum() else np.zeros(0)
        return cls(flat, np.concatenate([[0], np.cumsum(lens)]), np.arange(len(lists)))


def _corr(a, b):
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def time_windows(fwhm, scan_dt, sigma=None):
    """(centre, flank start, flank end, profile) half-widths in minutes for a peak ``fwhm``, a scan interval
    ``scan_dt`` and, for measurements at a sibling-implied RT, the spread ``sigma`` of own-minus-sibling RT error."""
    fwhm, scan_dt = float(fwhm), float(scan_dt)
    s = float(sigma) if sigma is not None and np.isfinite(sigma) else 0.0
    wc = max(M_C * fwhm, N_C * scan_dt, s)
    wf0 = max(M_F0 * fwhm, wc + N_GAP * scan_dt)
    wf1 = max(M_F1 * fwhm, wf0 + N_F * scan_dt)
    wp = max(M_P * fwhm, wc + N_GAP * scan_dt, N_P * scan_dt)
    return wc, wf0, wf1, wp


def _half_max_width(t, y, j):
    """FWHM of the peak whose apex is sample ``j`` of the trace y(t), from the half-maximum crossings either side
    (linear interpolation); NaN when a side has no crossing inside the trace."""
    h = y[j] / 2.0
    n = len(y)
    if not (h > 0):
        return np.nan
    l = j
    while l > 0 and y[l] > h:
        l -= 1
    r = j
    while r < n - 1 and y[r] > h:
        r += 1
    if y[l] > h or y[r] > h:
        return np.nan
    tl = t[l] + (h - y[l]) / (y[l + 1] - y[l]) * (t[l + 1] - t[l])
    tr = t[r - 1] + (y[r - 1] - h) / (y[r - 1] - y[r]) * (t[r] - t[r - 1])
    return float(tr - tl)


def _scan_interval(rt_arrays):
    """Median time between consecutive scans, over the scan series given (one per isolation window, or MS1)."""
    d = [float(np.median(np.diff(r))) for r in rt_arrays if len(r) >= 3]
    d = [v for v in d if np.isfinite(v) and v > 0]
    return float(np.median(d)) if d else np.nan


def _peak_widths(g, rows, rt):
    """FWHMs (min) of the summed top-K_FRAG library-fragment trace around the own apex of the calibration ``rows``."""
    out = []
    if len(rows) > MAX_WIDTH_ROWS:
        rows = rows[np.linspace(0, len(rows) - 1, MAX_WIDTH_ROWS).astype(np.int64)]
    for i in rows:
        i = int(i)
        rts = g["win_rt"][g["row_win"][i]]; idx = g["win_idx"][g["row_win"][i]]
        fm = np.asarray(g["fmz"][i], dtype=np.float64); fi = np.asarray(g["fint"][i], dtype=np.float64)
        if len(fm) == 0 or len(rts) < 5:
            continue
        j = int(np.searchsorted(rts, rt[i]))
        a, b = max(0, j - WIDTH_HALF_SCANS), min(len(rts), j + WIDTH_HALF_SCANS + 1)
        if b - a < 5:
            continue
        fm = fm[np.argsort(-fi)[:K_FRAG]]
        y = np.stack([g["extract"](g["ms2"][s], fm, g["ppm"]) for s in idx[a:b]]).sum(axis=1)
        t = rts[a:b]
        k0 = int(np.argmin(np.abs(t - rt[i])))
        lo, hi = max(0, k0 - 2), min(len(y), k0 + 3)
        w = _half_max_width(t, y, lo + int(np.argmax(y[lo:hi])))
        if np.isfinite(w) and w > 0:
            out.append(w)
    return np.asarray(out, dtype=float)


def _robust_sd(x):
    x = np.asarray(x, dtype=float); x = x[np.isfinite(x)]
    if len(x) < MIN_WIDTH_PEAKS:
        return np.nan
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


def _first_search_widths(peak_fwhm, levels):
    """The first search's median peak FWHM for each time channel in ``levels`` plus the run-wide value (their
    median), or None when it gave none. ``peak_fwhm``: one value per time channel, indexed by time channel, or a
    single value for the whole run. A channel without a usable value takes the run-wide one."""
    if peak_fwhm is None:
        return None
    v = np.atleast_1d(np.asarray(peak_fwhm, dtype=float)).ravel()
    ok = np.isfinite(v) & (v > 0)
    if not ok.any():
        return None
    pooled = float(np.median(v[ok]))
    if len(v) == 1:
        return [pooled] * (len(levels) + 1)
    out = []
    for lv in levels:
        k = int(lv) if float(lv).is_integer() else -1
        out.append(float(v[k]) if 0 <= k < len(v) and ok[k] else pooled)
    return out + [pooled]


def _windows(g, fdx, calib_rows, mode="auto", ph=None, drt=None, peak_fwhm=None, crosscheck=False):
    """Per-row time windows. Rows are grouped by time channel (one group without timePlex); tP_decoy rows and rows
    without a channel use the run-wide values. Returns ``row_grp`` (group of each row; the last group is run-wide),
    ``W2`` / ``W1`` (groups x 4 half-widths for the MS2 and the MS1 measurements) and ``win_info`` for the log.

    ``mode`` 'fixed': FIXED_WINDOWS everywhere. 'auto': time_windows() of the group's median peak FWHM, the run's
    scan intervals and, when ``drt`` is given (own-minus-sibling RT error of the first-pass-confident rows, NaN
    elsewhere), its robust SD in the group. The peak FWHM is ``peak_fwhm``, the first search's value per time
    channel; only without one is it measured at the calibration rows' own apexes (see the module docstring for why
    that is the fallback). ``crosscheck``: also measure it there and report it beside the first search's value
    (meaningful when the calibration rows are identifications)."""
    n = len(fdx)
    tc = pd.to_numeric(fdx["time_channel"], errors="coerce").to_numpy(dtype=float) if "time_channel" in fdx.columns \
        else np.zeros(n)
    real = np.isfinite(tc) & (~np.asarray(ph, dtype=bool) if ph is not None else True)
    levels = np.unique(tc[real])
    G = len(levels)
    row_grp = np.full(n, G, dtype=np.int64)
    for k, v in enumerate(levels):
        row_grp[real & (tc == v)] = k
    fixed = np.tile(np.asarray(FIXED_WINDOWS, dtype=float), (G + 1, 1))
    if str(mode).lower() == "fixed":
        return dict(row_grp=row_grp, W2=fixed, W1=fixed.copy(), win_info=None)
    dt2, dt1 = _scan_interval(list(g["win_rt"].values())), _scan_interval([g["m1rt"]])
    first = _first_search_widths(peak_fwhm, levels)
    widths, rows_fwhm = None, None
    if first is None or crosscheck:                    # the width the calibration rows' fragment traces read
        rt = pd.to_numeric(fdx["rt"], errors="coerce").to_numpy()
        cal = np.asarray(calib_rows, dtype=np.int64)
        cal = cal[np.isfinite(rt[cal]) & (row_grp[cal] < G)] if len(cal) else cal
        widths = [_peak_widths(g, cal[row_grp[cal] == k], rt) for k in range(G)]
        allw = np.concatenate(widths) if widths else np.zeros(0)
        if len(allw) >= MIN_WIDTH_PEAKS:
            pooled = float(np.median(allw))
            rows_fwhm = [float(np.median(w)) if len(w) >= MIN_WIDTH_PEAKS else pooled for w in widths] + [pooled]
    if not np.isfinite(dt2):
        logger.warning(f"feature time windows: no MS2 scan interval; using the fixed windows {FIXED_WINDOWS} min")
        return dict(row_grp=row_grp, W2=fixed, W1=fixed.copy(), win_info=None)
    if first is not None:
        fwhm, source = first, "first search"
    elif rows_fwhm is not None:
        fwhm, source = rows_fwhm, "rows"
        logger.warning("feature time windows: no peak width from the first search; measured on the fragment traces "
                       "of the calibration rows instead (reads narrow when many of them are wrong matches)")
    else:
        logger.warning(f"feature time windows: no peak width from the first search and only "
                       f"{sum(len(w) for w in widths)} calibration peaks with a measurable width (need "
                       f"{MIN_WIDTH_PEAKS}); using the fixed windows {FIXED_WINDOWS} min")
        return dict(row_grp=row_grp, W2=fixed, W1=fixed.copy(), win_info=None)
    if drt is not None:
        drt = np.asarray(drt, dtype=float)
        s_all = _robust_sd(drt[row_grp < G])
        sig = [_robust_sd(drt[row_grp == k]) for k in range(G)]
        sig = [s if np.isfinite(s) else s_all for s in sig] + [s_all]
    else:
        sig = [np.nan] * (G + 1)
    dt1 = dt1 if np.isfinite(dt1) else dt2
    W2 = np.array([time_windows(f, dt2, s) for f, s in zip(fwhm, sig)])
    W1 = np.array([time_windows(f, dt1, s) for f, s in zip(fwhm, sig)])
    info = dict(levels=[float(v) for v in levels], fwhm=fwhm, source=source, rows_fwhm=rows_fwhm,
                n=[len(w) for w in widths] if widths is not None else None, dt2=dt2, dt1=dt1, sigma=sig)
    return dict(row_grp=row_grp, W2=W2, W1=W1, win_info=info)


def _log_windows(name, g):
    info = g.get("win_info")
    if info is None:
        logger.info(f"{name}: fixed time windows, centre +-{W_C} min, flanks {W_F0}-{W_F1} min, profile +-{W_P} min")
        return
    r = lambda v: [round(float(x), 4) for x in v]
    sig = info["sigma"]
    if info["source"] == "first search":
        width = f"median peak FWHM {r(info['fwhm'])} min (first search)"
        if info["rows_fwhm"] is not None:
            width += f", fragment traces of {info['n']} calibration rows read {r(info['rows_fwhm'])} min"
    else:
        width = f"median peak FWHM {r(info['fwhm'])} min from the fragment traces of {info['n']} calibration rows"
    logger.info(
        f"{name}: time windows set from this run. Time channels {info['levels']} (+ run-wide): {width}; scan "
        f"interval MS2 {info['dt2']:.4f} / MS1 {info['dt1']:.4f} min"
        + (f"; own-minus-sibling RT error SD {r(sig)} min" if np.isfinite(np.asarray(sig, dtype=float)).any() else "")
        + f". MS2 centre +-{r(g['W2'][:, 0])}, flanks {r(g['W2'][:, 1])}-{r(g['W2'][:, 2])}, profile "
          f"+-{r(g['W2'][:, 3])}; MS1 centre +-{r(g['W1'][:, 0])}, flanks {r(g['W1'][:, 1])}-{r(g['W1'][:, 2])}, "
          f"profile +-{r(g['W1'][:, 3])} min")


def _context(fdx, spectra, frag_mz, frag_int, ppm, calib_rows, ms1_cap_ppm=None, isotopes=False, windows="auto",
             ph=None, drt=None, peak_fwhm=None, crosscheck=False):
    from src.ms2_xchannel_lib import _extract_fast
    ms2, ms1 = spectra.ms2scans, spectra.ms1scans
    pm = np.array([s.prec_mz for s in ms2]); srt = np.array([s.RT for s in ms2])
    win_idx, win_rt = {}, {}
    for w in np.unique(pm):
        idx = np.flatnonzero(pm == w); o = np.argsort(srt[idx])
        win_idx[w] = idx[o]; win_rt[w] = srt[idx][o]
    wins = np.array(sorted(win_idx))
    wm = pd.to_numeric(fdx["window_mz"], errors="coerce").to_numpy()
    j = np.clip(np.searchsorted(wins, wm), 0, len(wins) - 1); j0 = np.clip(j - 1, 0, len(wins) - 1)
    row_win = np.where(np.abs(wins[j0] - wm) < np.abs(wins[j] - wm), wins[j0], wins[j])
    mz = pd.to_numeric(fdx["mz"], errors="coerce").to_numpy()
    z = pd.to_numeric(fdx["z"], errors="coerce").to_numpy(dtype=float) if "z" in fdx.columns \
        else np.full(len(fdx), np.nan)
    # MS1 self-calibration at the calibration rows' own MS1 scans
    s1 = pd.to_numeric(fdx["Ms1_spec_id"], errors="coerce").to_numpy() if "Ms1_spec_id" in fdx.columns \
        else np.full(len(fdx), np.nan)
    pos = getattr(spectra, "scan_pos", {})
    errs = []
    for i in calib_rows[::max(1, len(calib_rows) // 5000)]:
        p = pos.get(int(s1[i])) if np.isfinite(s1[i]) else None
        if p is None or p[0] != 1:
            continue
        s = ms1[p[1]]
        a, b = np.searchsorted(s.mz, mz[i] * (1 - 20e-6)), np.searchsorted(s.mz, mz[i] * (1 + 20e-6))
        if b > a:
            k = a + int(np.argmax(s.intens[a:b])); errs.append((s.mz[k] - mz[i]) / mz[i] * 1e6)
    if len(errs) >= 50:
        errs = np.asarray(errs); off = float(np.median(errs))
        tol = max(3 * 1.4826 * float(np.median(np.abs(errs - off))), 3.0)
    else:
        off, tol = 0.0, 10.0
    # Crowded runs (9-plex): many calibration rows are wrong matches and inflate the spread (JD0424: +-14 ppm vs
    # JMod's optimised 3.6 ppm). Cap at 1.5x JMod's own MS1 tolerance and re-centre within the cap.
    if ms1_cap_ppm is not None and np.isfinite(ms1_cap_ppm) and ms1_cap_ppm > 0:
        cap = max(1.5 * float(ms1_cap_ppm), 3.0)
        if tol > cap:
            near = errs[np.abs(errs - off) <= cap] if len(errs) else errs
            off = float(np.median(near)) if len(near) >= 50 else off
            logger.info(f"MS1 evidence window {tol:.2f} ppm capped at {cap:.2f} ppm (1.5x JMod MS1 tolerance)")
            tol = cap
    g = dict(ms2=ms2, ms1=ms1, win_idx=win_idx, win_rt=win_rt, row_win=row_win, m1rt=np.array([s.RT for s in ms1]),
             mz=mz, z=z, iso=bool(isotopes), fmz=frag_mz, fint=frag_int, ppm=float(ppm), off=off, tol=tol,
             extract=_extract_fast)
    g.update(_windows(g, fdx, calib_rows, windows, ph, drt, peak_fwhm, crosscheck))
    return g


def _measure(i, c, ms2_feats=True):
    """MS2 projection + MS1 M0 evidence around RT ``c`` in row i's own window. Keys use the xt_imp_ names."""
    g = _G
    out = {}
    rts = g["win_rt"][g["row_win"][i]]; idx = g["win_idx"][g["row_win"][i]]
    wc, wf0, wf1, wp = g["W2"][g["row_grp"][i]]              # this row's time windows, MS2 and MS1
    wc1, wf01, wf11, wp1 = g["W1"][g["row_grp"][i]]
    a, b = np.searchsorted(rts, c - wf1), np.searchsorted(rts, c + wf1)
    fm = np.asarray(g["fmz"][i], dtype=np.float64); fi = np.asarray(g["fint"][i], dtype=np.float64)
    if b - a < 5 or len(fm) == 0:
        return out
    top = np.argsort(-fi)[:K_FRAG]; fm = fm[top]; l = np.sqrt(np.clip(fi[top], 0, None))
    if l.sum() <= 0:
        return out
    ln = l / np.linalg.norm(l)
    dt = rts[a:b] - c
    X = np.stack([g["extract"](g["ms2"][s], fm, g["ppm"]) for s in idx[a:b]])
    sq = np.sqrt(X); p = sq @ ln
    C = np.abs(dt) <= wc; F = (np.abs(dt) >= wf0) & (np.abs(dt) <= wf1); P = np.abs(dt) <= wp
    if ms2_feats:
        if C.any() and F.any():
            out["xt_imp_prom"] = float(np.log2((p[C].max() + 1) / (np.median(p[F]) + 1)))
        if C.any():
            nr = np.linalg.norm(sq[C], axis=1)
            out["xt_imp_cos"] = float(np.where(nr > 0, (sq[C] @ ln) / np.where(nr > 0, nr, 1), 0).max())
            out["xt_imp_nfrag"] = float((X[C] > 0).sum(axis=1).max())
        if P.sum() >= 3:
            XP = X[P]; tot = XP.sum(axis=1)
            cc = [_corr(XP[:, f], tot - XP[:, f]) for f in range(XP.shape[1]) if (XP[:, f] > 0).sum() >= 3]
            cc = [v for v in cc if np.isfinite(v)]
            if cc:
                out["xt_imp_corr"] = float(np.mean(cc))
            if p[P].max() > 0:
                out["xt_imp_apexoff"] = float(abs(dt[P][int(np.argmax(p[P]))]))
    m1rt = g["m1rt"]
    a1, b1 = np.searchsorted(m1rt, c - wf11), np.searchsorted(m1rt, c + wf11)
    if b1 - a1 >= 5:
        cm = g["mz"][i] * (1 + g["off"] * 1e-6); tol = g["tol"]
        m0 = np.zeros(b1 - a1)
        for k, s in enumerate(g["ms1"][a1:b1]):
            lo, hi = np.searchsorted(s.mz, cm * (1 - tol * 1e-6)), np.searchsorted(s.mz, cm * (1 + tol * 1e-6))
            if hi > lo:
                m0[k] = float(s.intens[lo:hi].max())
        d1 = m1rt[a1:b1] - c
        C1 = np.abs(d1) <= wc1; F1 = (np.abs(d1) >= wf01) & (np.abs(d1) <= wf11); P1 = np.abs(d1) <= wp1
        if C1.any() and F1.any():
            out["xt_imp_ms1_prom"] = float(np.log2((m0[C1].max() + 1) / (np.median(m0[F1]) + 1)))
        if P1.sum() >= 3:
            v = _corr(m0[P1], np.interp(d1[P1], dt, p))
            if np.isfinite(v):
                out["xt_imp_ms1_corr"] = v
        if g.get("iso") and P1.sum() >= 5:
            out.update(_isotopes(i, [s for s, keep in zip(g["ms1"][a1:b1], P1) if keep], m0[P1], d1[P1], wc1))
    return out


def _isotopes(i, scans, t0, d1, wc=W_C):
    """MS1 isotope-envelope evidence for row i. ``scans``: the MS1 scans within the profile window of the centre,
    ``t0`` their M0 trace, ``d1`` their RT offsets from the centre, ``wc`` the centre half-width."""
    g = _G
    out = {}
    zi = g["z"][i]
    if not (np.isfinite(zi) and zi > 0):
        return out
    tol = g["tol"]

    def trace(k):
        ck = (g["mz"][i] + k * NEUTRON / zi) * (1 + g["off"] * 1e-6)
        t = np.zeros(len(scans))
        for q, s in enumerate(scans):
            lo, hi = np.searchsorted(s.mz, ck * (1 - tol * 1e-6)), np.searchsorted(s.mz, ck * (1 + tol * 1e-6))
            if hi > lo:
                t[q] = float(s.intens[lo:hi].max())
        return t

    tm, t1, t2 = trace(-1), trace(1), trace(2)
    cc = [v for v in (_corr(t1, t0), _corr(t2, t0)) if np.isfinite(v)]
    if cc:
        out["xt_imp_iso_corr"] = float(np.mean(cc))
    C = np.abs(d1) <= wc
    if C.any():
        j = np.flatnonzero(C)[int(np.argmax(t0[C]))]            # the M0 apex scan
        if tm[j] > 0:
            out["xt_imp_iso_m1"] = float(np.clip(np.log2(tm[j] / max(t0[j], 1.0)), -8.0, 8.0))
        elif t0[j] > 0:
            out["xt_imp_iso_m1"] = -9.0
        if t0[j] > 0:
            lam = AVERAGINE_M1_PER_DA * (g["mz"][i] - PROTON) * zi
            out["xt_imp_iso_any"] = float(t1[j] > 0 or t2[j] > 0)
            out["xt_imp_iso_r1_err"] = float(min(abs(np.log2((t1[j] / t0[j] + 0.01) / (lam + 0.01))), 8.0))
    return out


def _work(args):
    rows, centres, ms2_feats, keys = args
    res = {k: np.full(len(rows), np.nan) for k in keys}
    for j, (i, c) in enumerate(zip(rows, centres)):
        o = _measure(int(i), float(c), ms2_feats)
        for k in keys:
            v = o.get(k)
            if v is not None:
                res[k][j] = v
    return rows, res


def _run(rows, centres, ms2_feats, keys, n_total, nproc):
    res = {k: np.full(n_total, np.nan) for k in keys}
    if len(rows) == 0:
        return res
    chunks = [(r, c, ms2_feats, keys) for r, c in zip(np.array_split(rows, max(1, 8 * nproc)),
                                                         np.array_split(centres, max(1, 8 * nproc))) if len(r)]
    try:
        if nproc > 1:
            with mp.get_context("fork").Pool(nproc) as pool:
                parts = pool.map(_work, chunks)
        else:
            parts = [_work(ch) for ch in chunks]
    except Exception as e:  # pragma: no cover - fork unavailable
        logger.warning(f"MS1/MS2 evidence features: parallel run failed ({e}); running serially")
        parts = [_work(ch) for ch in chunks]
    for r, part in parts:
        for k in keys:
            res[k][r] = part[k]
    return res


def ms1_apex_features(fdx, spectra, frag_mz, frag_int, ppm, nproc=1, ms1_cap_ppm=None, isotopes=False,
                      windows="auto", ph=None, peak_fwhm=None):
    """xo_ms1_prom / xo_ms1_corr at every row's own apex (column ``rt``); with ``isotopes`` also xo_iso_*.
    ``windows``: 'auto' (time windows from this run's peak width, see _windows) or 'fixed'; ``ph``: the tP_decoy
    rows, which take no part in the calibration and use the run-wide windows; ``peak_fwhm``: the first search's
    median peak FWHM per time channel (RunState.peak_fwhm_by_channel)."""
    dec = fdx["is_decoy"].to_numpy().astype(bool)
    coeff = pd.to_numeric(fdx["coeff"], errors="coerce").fillna(0).to_numpy()
    t = np.flatnonzero(~dec & ~np.asarray(ph, dtype=bool)) if ph is not None else np.flatnonzero(~dec)
    calib = t[coeff[t] >= np.quantile(coeff[t], 0.8)] if len(t) else t
    _G.clear(); _G.update(_context(fdx, spectra, frag_mz, frag_int, ppm, calib, ms1_cap_ppm, isotopes, windows, ph,
                                    peak_fwhm=peak_fwhm))
    _log_windows("--ms1_apex_features", _G)
    rt = pd.to_numeric(fdx["rt"], errors="coerce").to_numpy()
    rows = np.flatnonzero(np.isfinite(rt))
    keys = ["xt_imp_ms1_prom", "xt_imp_ms1_corr"] + (list(IMPLIED_ISO_FEATURES) if isotopes else [])
    r = _run(rows, rt[rows], False, keys, len(fdx), nproc)
    out = pd.DataFrame({"xo_ms1_prom": r["xt_imp_ms1_prom"], "xo_ms1_corr": r["xt_imp_ms1_corr"]}, index=fdx.index)
    for f, s in APEX_SENTINELS.items():
        out[f] = out[f].fillna(s)
    if isotopes:
        for k, s in ISO_SENTINELS.items():
            out["xo_" + k] = pd.Series(r["xt_imp_" + k], index=fdx.index).fillna(s)
    logger.info(f"--ms1_apex_features: MS1 offset {_G['off']:+.2f} ppm, window +-{_G['tol']:.2f} ppm; MS1 apex "
                f"peak (prominence > 1) in {np.mean(out.xo_ms1_prom.to_numpy()[~dec] > 1):.3f} of target rows, "
                f"{np.mean(out.xo_ms1_prom.to_numpy()[dec] > 1):.3f} of decoy rows")
    _G.clear()
    return out


def implied_rt(fdx, ph):
    """Median first-pass-confident sibling rt_error per row (NaN when none), following the tP_decoy sibling rule."""
    n = len(fdx)
    tc = pd.to_numeric(fdx["time_channel"], errors="coerce").to_numpy()
    err = pd.to_numeric(fdx["rt_error"], errors="coerce").to_numpy()
    q = pd.to_numeric(fdx["Qvalue"], errors="coerce").to_numpy()
    pv = pd.to_numeric(fdx["PredVal"], errors="coerce").to_numpy()
    key = (fdx["untag_prec"].astype(str) + "|" + fdx["is_decoy"].astype(int).astype(str)).to_numpy()
    real = ~ph & np.isfinite(tc)
    conf = real & (q < 0.01) & np.isfinite(err)
    ce = pd.DataFrame({"k": key[conf], "tc": tc[conf], "e": err[conf]}).groupby(["k", "tc"]).e.median()
    bp = pd.DataFrame({"k": key[real], "tc": tc[real], "p": pv[real]}).groupby(["k", "tc"]).p.max()
    sib, best = {}, {}
    for (k, t), e in ce.items():
        sib.setdefault(k, {})[t] = e
    for (k, t), p in bp.items():
        best.setdefault(k, {})[t] = p
    med = np.full(n, np.nan)
    for i in range(n):
        s = sib.get(key[i])
        if not s:
            continue
        if ph[i]:
            b = best.get(key[i], {})
            weakest = min(b, key=b.get) if b else None
            v = [e for t, e in s.items() if t != weakest]
        else:
            v = [e for t, e in s.items() if t != tc[i]]
        if v:
            med[i] = float(np.median(v))
    return med


def implied_rt_features(fdx, ph, spectra, frag_mz, frag_int, ppm, nproc=1, ms1_cap_ppm=None, isotopes=False,
                        windows="auto", peak_fwhm=None):
    """IMPLIED_RT_FEATURES aligned with ``fdx`` (needs first-pass PredVal / Qvalue); with ``isotopes`` also
    IMPLIED_ISO_FEATURES. ``windows``: 'auto' (time windows from this run's peak width and from how well its
    confident channels agree on a precursor's RT error, see _windows) or 'fixed'; ``peak_fwhm``: the first
    search's median peak FWHM per time channel (RunState.peak_fwhm_by_channel)."""
    err = pd.to_numeric(fdx["rt_error"], errors="coerce").to_numpy()
    rt = pd.to_numeric(fdx["rt"], errors="coerce").to_numpy()
    dec = fdx["is_decoy"].to_numpy().astype(bool)
    q = pd.to_numeric(fdx["Qvalue"], errors="coerce").to_numpy()
    med = implied_rt(fdx, ph)
    drt = err - med
    implied = (rt - err) + med
    has = np.isfinite(implied)
    conf = ~ph & ~dec & (q < 0.01)
    _G.clear(); _G.update(_context(fdx, spectra, frag_mz, frag_int, ppm, np.flatnonzero(conf),
                                    ms1_cap_ppm, isotopes, windows, ph, np.where(conf, drt, np.nan),
                                    peak_fwhm=peak_fwhm, crosscheck=True))
    _log_windows("--implied_rt_features", _G)
    keys = [f for f in IMPLIED_RT_FEATURES if f.startswith("xt_imp")] + (list(IMPLIED_ISO_FEATURES) if isotopes else [])
    rows = np.flatnonzero(has)
    r = _run(rows, implied[rows], True, keys, len(fdx), nproc)
    out = pd.DataFrame({"xt_drt": drt, "xt_drt_abs": np.abs(drt), **r}, index=fdx.index)
    for f, s in IMPLIED_SENTINELS.items():
        out[f] = out[f].fillna(s)
    if isotopes:
        for k, s in ISO_SENTINELS.items():
            out["xt_imp_" + k] = out["xt_imp_" + k].fillna(s)
    t = ~dec
    logger.info(f"--implied_rt_features: {has.sum():,} rows with a confident sibling (real targets "
                f"{has[~ph & t].mean():.3f}, real decoys {has[~ph & dec].mean() if (~ph & dec).any() else 0:.3f}, "
                f"tP_decoy targets {has[ph & t].mean() if (ph & t).any() else 0:.3f}); MS1 offset {_G['off']:+.2f} ppm, "
                f"window +-{_G['tol']:.2f} ppm")
    _G.clear()
    return out
