"""
Automatic MS2 fragment m/z recalibration from the first search (``--ms2_auto_calib``).

MS1 precursor m/z is aligned against RT, m/z and intensity (``MZRTfit``), but MS2
peaks were never corrected: fragments are matched in a fixed +-ppm box centred on
0, so a run whose fragments sit several ppm off loses real matches past one edge
and collects chance matches on the other.

Errors are measured on the confident first-search PSMs (the set ``empirical_fit``
keeps for the RT fit).  The first search only annotates fragments inside its own
tolerance, which would bias an offset near that edge back towards 0, so each PSM's
library fragments are re-extracted from its raw MS2 scan in a WIDE window, taking
every peak inside it.  The true matches form a peak on top of a flat chance
background, separated by a Gaussian + uniform mixture.

Model (ppm):  err = c + f_rt(scan RT) + f_mz(fragment m/z) + f_int(log10 peak intensity)
  - c by the mixture, each trend a modal local-linear smoother (the same
    ``fast_modal_lowess`` the MS1 alignment uses) fitted on the mixture's inliers
    and backfitted twice.
  - All three trends are always fitted (GATE = False): on the IO runs a term that
    does not help moved the held-out spread by -0.1% to +0.6%, i.e. never hurt.
    The held-out robust SD (fit on half of the peptides, split by sequence hash,
    scored on the other half, both ways round) is still logged as each term is
    added. With GATE = True a term is kept only if it cuts that SD by MIN_GAIN.
The final model is refitted on all PSMs with the kept terms and every MS2 peak is
moved by it (m/z * (1 - err * 1e-6)) before peak merging and the main search.
"""
import os
import zlib

import numpy as np
import pandas as pd

try:
    from src.logger import logger
except Exception:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

WIDE_PPM = 30.0          # re-extraction half-window
MAX_PSMS = 20000         # most confident PSMs used (by hyperscore)
MIN_FRAGS = 2000         # below this many inlier fragments, do nothing
GATE = False             # True: keep a trend only if it generalises (MIN_GAIN)
MIN_GAIN = 0.01          # with GATE, a trend must cut held-out robust SD by >= 1%
TERMS = ("rt", "mz", "int")
_LOWESS = {"rt": dict(local_frac=0.1, anchors=200, grid_size=200),
           "mz": dict(local_frac=0.2, anchors=200, grid_size=200),
           "int": dict(local_frac=0.2, anchors=200, grid_size=200)}


def collect_fragment_errors(ms2scans, ms2_by_id, psms, store, wide_ppm=WIDE_PPM, max_psms=MAX_PSMS):
    """Every (library fragment, scan peak) pair within +-wide_ppm, for the confident PSMs."""
    if "hyperscore" in psms.columns and len(psms) > max_psms:
        psms = psms.nlargest(max_psms, "hyperscore")
    w = wide_ppm * 1e-6
    parts = []
    for pid, (seq, z, sid) in enumerate(zip(psms["seq"], psms["z"], psms["spec_id"])):
        # timePlex stores one entry per time channel, key + (channel,); the
        # fragments are the same in every channel
        idx = store.key_to_idx.get((seq, float(z)))
        if idx is None:
            idx = store.key_to_idx.get((seq, float(z), 0))
        si = ms2_by_id.get(int(sid))
        if idx is None or si is None:
            continue
        theo = np.array([v[0] for v in store.get_frags(idx).values() if v[1] > 0], dtype=np.float64)
        if theo.size == 0:
            continue
        scan = ms2scans[si]
        mz = np.asarray(scan.mz, dtype=np.float64)
        it = np.asarray(scan.intens, dtype=np.float64)
        lo = np.searchsorted(mz, theo * (1 - w))
        hi = np.searchsorted(mz, theo * (1 + w))
        n = hi - lo
        if n.sum() == 0:
            continue
        j = np.repeat(np.arange(theo.size), n)
        k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + np.repeat(lo, n)
        parts.append(pd.DataFrame({
            "psm": pid, "seq": seq, "rt": float(scan.RT), "mz": theo[j],
            "lint": np.log10(np.maximum(it[k], 1.0)), "err": (mz[k] - theo[j]) / theo[j] * 1e6}))
    if not parts:
        return pd.DataFrame(columns=["psm", "seq", "rt", "mz", "lint", "err"])
    return pd.concat(parts, ignore_index=True)


def _em_center(e, wide_ppm):
    """Gaussian (true matches) + uniform (chance) over +-wide_ppm; starts at the histogram mode."""
    h, edges = np.histogram(e, bins=np.arange(-wide_ppm, wide_ppm + 0.25, 0.25))
    hs = np.convolve(h, np.ones(5) / 5, mode="same")
    mu, sd, pi = float(edges[np.argmax(hs)] + 0.125), 2.0, 0.3
    u = 1.0 / (2 * wide_ppm)
    for _ in range(100):
        g = pi * np.exp(-0.5 * ((e - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        r = g / (g + (1 - pi) * u)
        pi = float(r.mean())
        mu = float(np.sum(r * e) / r.sum())
        sd = max(float(np.sqrt(np.sum(r * (e - mu) ** 2) / r.sum())), 0.2)
    g = pi * np.exp(-0.5 * ((e - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    return mu, sd, pi, g / (g + (1 - pi) * u)


def _rsd(x):
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


class MS2Calibration:
    """err(rt, mz, log10 intensity) in ppm; each trend flat outside its fitted range."""

    _COL = {"rt": "rt", "mz": "mz", "int": "lint"}

    def __init__(self, terms):
        self.terms = tuple(terms)
        self.c = 0.0
        self.fits = {}
        self.sd = np.nan
        self.pi = np.nan

    def _term(self, t, x):
        f = self.fits[t]
        return f(np.clip(np.asarray(x, dtype=float), f.x_[0], f.x_[-1]))

    def predict_table(self, T):
        out = np.full(len(T), self.c)
        for t in self.fits:
            out = out + self._term(t, T[self._COL[t]].to_numpy())
        return out

    def predict(self, rt, mz, lint):
        out = np.full(np.shape(mz), self.c, dtype=float)
        if "rt" in self.fits:
            out = out + float(self._term("rt", [rt])[0])
        if "mz" in self.fits:
            out = out + self._term("mz", mz)
        if "int" in self.fits:
            out = out + self._term("int", lint)
        return out

    def fit(self, T, wide_ppm=WIDE_PPM):
        from src.rt_alignment import fast_modal_lowess
        e = T["err"].to_numpy()
        self.c, self.sd, self.pi, post = _em_center(e, wide_ppm)
        inl = post > 0.5
        res = e - self.c
        for _ in range(2):
            for t in self.terms:
                x = T[self._COL[t]].to_numpy()
                partial = res + (self._term(t, x) if t in self.fits else 0.0)
                self.fits[t] = fast_modal_lowess(x[inl], partial[inl], **_LOWESS[t])
                res = partial - self._term(t, x)
            shift = float(np.median(res[inl]))
            self.c += shift
            res = res - shift
            s = _rsd(res[inl])
            inl = np.abs(res) < 4 * s
        self.sd = _rsd(res[inl])
        return self


def _heldout_sd(T, terms, wide_ppm):
    """Robust SD of held-out residuals (2-fold by sequence), on each fold's constant-model inliers."""
    fold = np.array([zlib.crc32(s.encode()) & 1 for s in T["seq"]])
    sds = []
    for a in (0, 1):
        tr, te = T[fold == a], T[fold != a]
        m = MS2Calibration(terms).fit(tr, wide_ppm)
        _, _, _, post = _em_center(te["err"].to_numpy(), wide_ppm)
        r = te["err"].to_numpy() - m.predict_table(te)
        sds.append(_rsd(r[post > 0.5]))
    return float(np.mean(sds))


def fit_ms2_calibration(T, wide_ppm=WIDE_PPM):
    """Constant + RT / m/z / intensity trends, each logged with its held-out SD; with GATE only the ones that generalise."""
    kept = []
    best = _heldout_sd(T, kept, wide_ppm)
    report = [("constant", best, True)]
    for t in TERMS:
        sd = _heldout_sd(T, kept + [t], wide_ppm)
        keep = (sd < best * (1 - MIN_GAIN)) if GATE else True
        report.append((t, sd, keep))
        if keep:
            kept.append(t)
            best = sd
    return MS2Calibration(kept).fit(T, wide_ppm), report


def ms2_tolerance_sigma(resid, wide_ppm=WIDE_PPM):
    """SD of the calibrated fragment errors: the narrow component of a zero-mean
    two-component GMM, the same estimator the MS1 tolerance is built on."""
    from src.rt_alignment import fit_zero_mean_gmm_1d
    r = np.asarray(resid, dtype=float)
    r = r[np.isfinite(r) & (np.abs(r) <= wide_ppm)]
    _, sig = fit_zero_mean_gmm_1d(r, n_components=2)
    return float(np.min(sig))


TOL_BINS = 10            # intensity bins for the per-peak tolerance curve
TOL_MIN = 1.5            # ppm floor of any per-peak window


def core_sd(a, L, n_iter=300):
    """SD of the narrow component of a zero-mean narrow Gaussian + broad Gaussian + uniform mixture,
    fitted by EM to |residual| (a <= L; folded, so the uniform density is 1/L). The broad component takes
    the excess near the true m/z that is not centroid error (merged and neighbouring peaks), which a
    coverage window counts as real."""
    a = np.asarray(a, dtype=np.float64)
    if a.size < 50:
        return np.nan
    s1, s2, p1, p2 = 1.5, 6.0, 0.4, 0.2
    u = 1.0 / L
    c = np.sqrt(2.0 / np.pi)
    for _ in range(n_iter):
        g1 = p1 * c / s1 * np.exp(-0.5 * (a / s1) ** 2)
        g2 = p2 * c / s2 * np.exp(-0.5 * (a / s2) ** 2)
        t = g1 + g2 + (1.0 - p1 - p2) * u
        r1, r2 = g1 / t, g2 / t
        p1, p2 = float(r1.mean()), float(r2.mean())
        s1 = max(float(np.sqrt(np.sum(r1 * a * a) / r1.sum())), 0.2)
        s2 = max(float(np.sqrt(np.sum(r2 * a * a) / r2.sum())), 1.5 * s1)
        if not np.isfinite(s1 + s2 + p1 + p2):
            return np.nan
    if p1 < 0.05:                       # no narrow component to speak of
        return np.nan
    return s1


def tolerance_curve(resid, lint, pred, wide_ppm=WIDE_PPM, cov=0.99, n_bins=TOL_BINS, core_k=0.0):
    """Per intensity bin, the half-width that keeps `cov` of the real fragment matches, or with core_k > 0
    core_k x the SD of the narrow (centroid-error) component of the bin's errors (see core_sd).

    Every peak within +-wide_ppm of a library fragment was collected, so after calibration the
    residuals are complete only within +-L, L = wide_ppm - max|correction|. Real matches are the
    excess over the flat chance background, whose density comes from the outer 5 ppm of that range;
    no distribution shape is assumed. Windows are made non-increasing with intensity (a brighter
    peak never gets a wider window than a dimmer one) and clipped to [TOL_MIN, L].
    Returns (median log10 intensity per bin, window ppm per bin, per-bin table rows).
    """
    L = float(wide_ppm - np.max(np.abs(pred)) - 0.5)
    lo_band = L - 5.0
    ok = np.isfinite(resid) & (np.abs(resid) <= L)
    r, li = np.abs(resid[ok]), lint[ok]
    q = pd.qcut(li, n_bins, labels=False, duplicates="drop")
    grid = np.arange(0.25, L + 1e-9, 0.25)
    xs, ws, rows = [], [], []
    for b in range(int(q.max()) + 1):
        rb = np.sort(r[q == b])
        bg = np.sum(rb >= lo_band) / (2 * (L - lo_band))          # chance matches per ppm
        n_true = len(rb) - bg * 2 * L
        if n_true < 200:
            continue
        w = float(core_k * core_sd(rb, L)) if core_k > 0 else np.nan    # --ms2_tol_core_k
        if not (np.isfinite(w) and w > 0):                           # coverage rule (core_k 0, or a failed fit)
            if core_k > 0:
                logger.warning(f"--ms2_tol_core_k: no narrow component in intensity bin {b}; coverage window used")
            beyond = len(rb) - np.searchsorted(rb, grid, side="right")
            out = (beyond - bg * 2 * (L - grid)) / n_true
            hit = np.nonzero(out <= 1 - cov)[0]
            w = float(grid[hit[0]]) if len(hit) else L
        xs.append(float(np.median(li[q == b])))
        ws.append(w)
        rows.append((b, xs[-1], len(rb), int(n_true), w))
    ws = np.clip(np.maximum.accumulate(np.asarray(ws)[::-1])[::-1], TOL_MIN, L)
    rows = [r_[:4] + (float(w),) for r_, w in zip(rows, ws)]
    return np.asarray(xs, dtype=np.float64), np.asarray(ws, dtype=np.float64), rows


def tolerance_curve_mz(resid, lint, mz, pred, wide_ppm=WIDE_PPM, cov=0.99, beta=0.5, n_bins=TOL_BINS, n_mz=4,
                       min_cell=500, core_k=0.0):
    """Window = level(intensity) x (fragment m/z / m_ref)^beta.

    Orbitrap peaks widen in ppm roughly with sqrt(m/z), so at equal intensity a heavier fragment's centroid
    is less precise (beta = 0.5; the fitted value on JD0424 in-run data was 0.56-0.70). Per intensity decile x
    m/z quartile cell, the `cov` window is found as in tolerance_curve (excess over the flat background); each
    decile's level is the mean over its m/z cells of log(window) - beta * log(cell m/z / m_ref). On held-out
    JD0424 data this gave more coverage AND fewer chance matches than intensity alone at 95/99/99.9%.
    Returns (median log10 intensity per decile, window ppm at m_ref per decile, m_ref, L, rows).
    """
    L = float(wide_ppm - np.max(np.abs(pred)) - 0.5)
    lo_band = L - 5.0
    ok = np.isfinite(resid) & (np.abs(resid) <= L)
    r, li, m = np.abs(resid[ok]), lint[ok], mz[ok]
    m_ref = float(np.median(m))
    qi = pd.qcut(li, n_bins, labels=False, duplicates="drop")
    e_m = np.quantile(m, np.linspace(0, 1, n_mz + 1))
    qm = np.clip(np.searchsorted(e_m, m, side="right") - 1, 0, n_mz - 1)
    grid = np.arange(0.25, L + 1e-9, 0.25)
    xs, levels, rows = [], [], []
    for b in range(int(qi.max()) + 1):
        acc = []
        for j in range(n_mz):
            k = (qi == b) & (qm == j)
            if k.sum() < min_cell:
                continue
            rb = np.sort(r[k])
            bg = np.sum(rb >= lo_band) / (2 * (L - lo_band))
            n_true = len(rb) - bg * 2 * L
            if n_true < 100:
                continue
            w = float(core_k * core_sd(rb, L)) if core_k > 0 else np.nan    # --ms2_tol_core_k
            if not (np.isfinite(w) and w > 0):                           # coverage rule (core_k 0, or a failed fit)
                if core_k > 0:
                    logger.warning(f"--ms2_tol_core_k: no narrow component in intensity bin {b}, m/z bin {j}; "
                                   f"coverage window used")
                out = (len(rb) - np.searchsorted(rb, grid, side="right") - bg * 2 * (L - grid)) / n_true
                hit = np.nonzero(out <= 1 - cov)[0]
                w = float(grid[hit[0]]) if len(hit) else L
            acc.append(np.log(w) - beta * np.log(np.median(m[k]) / m_ref))
            rows.append((b, j, float(np.median(li[k])), float(np.median(m[k])), int(k.sum()), w))
        if acc:
            xs.append(float(np.median(li[qi == b])))
            levels.append(float(np.exp(np.mean(acc))))
    ws = np.clip(np.maximum.accumulate(np.asarray(levels)[::-1])[::-1], TOL_MIN, L)
    return np.asarray(xs, dtype=np.float64), np.asarray(ws, dtype=np.float64), m_ref, L, rows


BETA_GRID = (-0.25, 0.0, 0.25, 0.5, 0.75, 1.0)
BETA_MIN_PAIRS = 20000   # fewer calibration pairs than this: use the instrument default
BETA_COV_SLACK = 0.0005  # betas within this much held-out coverage of the best count as tied (then fewest chance wins)


def instrument_default_beta(path):
    """m/z exponent from the analyser named in the mzML header: an Orbitrap's resolving power falls as
    1/sqrt(m/z), so peak width in ppm grows as sqrt(m/z) (0.5); a TOF / Astral analyser's resolving power is
    roughly flat with m/z (0). Unknown or unreadable (e.g. a .raw file): 0.5."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(60000).decode("utf-8", "ignore")
    except Exception:
        return 0.5, "unreadable header"
    import re
    if re.search(r"Astral|timsTOF|time-of-flight|TOF", head, re.I):
        return 0.0, "TOF / Astral analyser"
    if re.search(r"Orbitrap|Exploris|Q Exactive|Fusion|Eclipse|Ascend", head, re.I):
        return 0.5, "Orbitrap analyser"
    return 0.5, "analyser not recognised"


def _pair_windows(lint, mz, xs, ws, m_ref, beta, L):
    w = np.interp(lint, xs, ws)
    if beta:
        w = w * (mz / m_ref) ** beta
    return np.clip(w, TOL_MIN, L)


def _heldout_score(resid, lint, w, L, n_bins=TOL_BINS):
    """Held-out coverage (real matches inside their own window) and expected chance matches admitted,
    with the flat background density estimated per intensity bin from the outer 5 ppm."""
    a = np.abs(resid)
    ok = a <= L
    a, li, w = a[ok], lint[ok], w[ok]
    q = pd.qcut(li, n_bins, labels=False, duplicates="drop")
    lost = real = chance = 0.0
    for b in np.unique(q):
        k = q == b
        bg = np.sum(a[k] >= L - 5.0) / (2 * 5.0) / k.sum()          # chance matches per ppm, per pair
        real += k.sum() - bg * k.sum() * 2 * L
        lost += max(np.sum(a[k] > w[k]) - bg * np.sum(2 * (L - w[k])), 0.0)
        chance += bg * np.sum(2 * w[k])
    return 1 - lost / real, chance


def select_beta(T, resid, pred, wide_ppm=WIDE_PPM, cov=0.99, grid=BETA_GRID):
    """Choose the m/z exponent on held-out peptides (2-fold by sequence hash): for each beta the curve is
    learned on one half and scored on the other; keep the betas whose held-out coverage is within
    BETA_COV_SLACK of the best, and of those the one admitting the fewest chance matches."""
    fold = np.array([zlib.crc32(str(s).encode()) & 1 for s in T["seq"]])
    lint, mz = T["lint"].to_numpy(), T["mz"].to_numpy()
    rows = []
    for beta in grid:
        cv, ch = [], []
        for a in (0, 1):
            tr, te = fold == a, fold != a
            xs, ws, m_ref, L, _ = tolerance_curve_mz(resid[tr], lint[tr], mz[tr], pred[tr], wide_ppm, cov, beta)
            if len(xs) < 2:
                break
            w = _pair_windows(lint[te], mz[te], xs, ws, m_ref, beta, L)
            c, h = _heldout_score(resid[te], lint[te], w, L)
            cv.append(c); ch.append(h)
        if len(cv) == 2:
            rows.append((beta, float(np.mean(cv)), float(np.sum(ch))))
    if not rows:
        return None, rows
    best_cov = max(r[1] for r in rows)
    ok = [r for r in rows if r[1] >= best_cov - BETA_COV_SLACK]
    return min(ok, key=lambda r: r[2])[0], rows


def _plot_tol(resid, lint, xs, ws, path, fixed=10.0):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    rng = np.random.default_rng(0)
    s = rng.choice(len(resid), min(len(resid), 40000), replace=False)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.scatter(lint[s], resid[s], s=1, alpha=0.1, color="0.35", edgecolor="none")
    xx = np.linspace(np.min(lint), np.max(lint), 200)
    yy = np.interp(xx, xs, ws)
    ax.plot(xx, yy, color="C3", lw=1.5, label="per-peak window")
    ax.plot(xx, -yy, color="C3", lw=1.5)
    ax.plot(xs, ws, "o", color="C3", ms=3)
    ax.axhline(fixed, color="0.4", ls=":", label=f"fixed ±{fixed:g}")
    ax.axhline(-fixed, color="0.4", ls=":")
    ax.set_ylim(-20, 20)
    ax.set_xlabel("log10 peak intensity")
    ax.set_ylabel("fragment error after calibration (ppm)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def annotate_peak_windows(ms2scans, curve):
    """Attach each MS2 scan's per-peak windows (ppm half-widths, float32) as scan.tol_ppm and their
    maximum as scan.tol_ppm_max, from the learned curve (x knots, window at m_ref, m_ref, beta, floor,
    cap). Returns the median window over all peaks."""
    xs, ws, m_ref, beta, w_min, w_max = curve
    meds = []
    for sc in ms2scans:
        mz = np.asarray(sc.mz, dtype=np.float64)
        if mz.size == 0:
            sc.tol_ppm, sc.tol_ppm_max = np.zeros(0, np.float32), w_min
            continue
        li = np.log10(np.maximum(np.asarray(sc.intens, dtype=np.float64), 1.0))
        w = np.interp(li, xs, ws)
        if beta:
            w = w * (mz / m_ref) ** beta
        w = np.clip(w, w_min, w_max).astype(np.float32)
        sc.tol_ppm, sc.tol_ppm_max = w, float(w.max())
        meds.append(np.median(w))
    return float(np.median(meds)) if meds else float(np.median(ws))


def apply_ms2_calibration(ms2scans, model):
    """Move every MS2 peak by the model; re-sort a scan if a non-constant term reordered it."""
    for s in ms2scans:
        mz = np.asarray(s.mz, dtype=np.float64)
        if mz.size == 0:
            continue
        it = np.asarray(s.intens, dtype=np.float64)
        new = mz * (1.0 - model.predict(s.RT, mz, np.log10(np.maximum(it, 1.0))) * 1e-6)
        # the peak arrays keep their dtype (load_files.PEAK_MZ_DTYPE / PEAK_INT_DTYPE)
        mz_dtype, int_dtype = np.asarray(s.mz).dtype, np.asarray(s.intens).dtype
        if np.any(np.diff(new) < 0):
            o = np.argsort(new, kind="stable")
            new = new[o]
            s.intens = np.ascontiguousarray(it[o], dtype=int_dtype)
            mob = getattr(s, "mobility", None)
            if mob is not None and np.ndim(mob) == 1 and len(mob) == len(o):
                s.mobility = np.ascontiguousarray(np.asarray(mob)[o])
        s.mz = np.ascontiguousarray(new, dtype=mz_dtype)


def _plot(T, model, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    rng = np.random.default_rng(0)
    S = T.iloc[rng.choice(len(T), min(len(T), 30000), replace=False)]
    corr = S["err"].to_numpy() - model.predict_table(S)
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    b = np.arange(-WIDE_PPM, WIDE_PPM + 0.5, 0.5)
    ax[0].hist(S["err"], b, histtype="step", label="before")
    ax[0].hist(corr, b, histtype="step", label="after")
    ax[0].axvspan(-10, 10, color="0.9", zorder=0)
    ax[0].set_xlabel("fragment error (ppm)")
    ax[0].legend(frameon=False)
    near = np.abs(corr) < 4 * model.sd
    for a, t, xl in zip(ax[1:], TERMS, ("RT (min)", "fragment m/z", "log10 peak intensity")):
        x = S[MS2Calibration._COL[t]].to_numpy()
        a.scatter(x[near], S["err"].to_numpy()[near], s=1, alpha=0.1, color="0.4", edgecolor="none")
        if t in model.fits:
            xs = np.linspace(np.min(x), np.max(x), 200)
            others = model.c + sum(np.median(model._term(o, S[MS2Calibration._COL[o]].to_numpy()))
                                   for o in model.fits if o != t)
            a.plot(xs, others + model._term(t, xs), color="C1")
        else:
            a.axhline(float(np.median(model.predict_table(S))), color="C1", ls="--")
        a.set_xlabel(xl)
        a.set_ylabel("error (ppm)")
        a.set_title(f"{t}: {'fitted' if t in model.fits else 'not kept'}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def calibrate_ms2(dia_spectra, psms, store, results_folder=None, wide_ppm=WIDE_PPM, tol_cov=0.99, tol_mz_beta=None,
                  spectra_path=None, core_k=3.5):
    """Measure the MS2 error model on the first-search PSMs and apply it to every MS2 scan."""
    T = collect_fragment_errors(dia_spectra.ms2scans, dia_spectra.ms2_by_id, psms, store, wide_ppm)
    if len(T) == 0:
        logger.warning("--ms2_auto_calib: no fragment errors collected; MS2 left uncalibrated")
        return None
    c0, sd0, pi0, post = _em_center(T["err"].to_numpy(), wide_ppm)
    if (post > 0.5).sum() < MIN_FRAGS:
        logger.warning(f"--ms2_auto_calib: only {(post > 0.5).sum()} inlier fragments; MS2 left uncalibrated")
        return None
    model, report = fit_ms2_calibration(T, wide_ppm)
    logger.info(f"--ms2_auto_calib: {T.psm.nunique():,} PSMs, {len(T):,} fragment-peak pairs within +-{wide_ppm:g} ppm; "
                f"true-match centre {c0:+.2f} ppm (SD {sd0:.2f}, true share {pi0:.2f})")
    for t, sd, keep in report:
        logger.info(f"--ms2_auto_calib: held-out robust SD with {t:8s} {sd:.3f} ppm  {'kept' if keep else 'dropped'}")
    pred = model.predict_table(T)
    inl = np.abs(T["err"].to_numpy() - pred) < 4 * model.sd
    logger.info(f"--ms2_auto_calib: terms {['constant'] + list(model.fits)}; correction over inlier fragments "
                f"median {np.median(pred[inl]):+.2f} ppm (5-95%: {np.percentile(pred[inl], 5):+.2f} to "
                f"{np.percentile(pred[inl], 95):+.2f}); residual robust SD {model.sd:.2f} ppm")
    apply_ms2_calibration(dia_spectra.ms2scans, model)
    model.tol_sigma = ms2_tolerance_sigma(T["err"].to_numpy() - pred, wide_ppm)
    logger.info(f"--ms2_auto_calib: calibrated fragment error SD {model.tol_sigma:.2f} ppm "
                f"(narrow component of a zero-mean 2-GMM, as the MS1 tolerance uses)")
    resid, lint = T["err"].to_numpy() - pred, T["lint"].to_numpy()
    if tol_mz_beta is None:                       # intensity only
        xs, ws, rows = tolerance_curve(resid, lint, pred, wide_ppm, tol_cov, core_k=core_k)
        m_ref, beta, L = 1.0, 0.0, float(wide_ppm - np.max(np.abs(pred)) - 0.5)
        cols = ["bin", "median_log10_intensity", "pairs", "est_real_matches", "window_ppm"]
    else:                                         # intensity x m/z
        if str(tol_mz_beta).lower() == "auto":
            b0, why = instrument_default_beta(spectra_path) if spectra_path else (0.5, "no spectra path")
            if len(T) >= BETA_MIN_PAIRS:
                beta, beta_rows = select_beta(T, resid, pred, wide_ppm, tol_cov)
                for b_, c_, h_ in beta_rows:
                    logger.info(f"--ms2_tol_mz_beta auto: beta {b_:+.2f}: held-out coverage {c_:.4f}, chance matches {h_:,.0f}")
                if beta is None:
                    beta = b0
                logger.info(f"--ms2_tol_mz_beta auto: chose beta {beta:+.2f} (instrument default {b0:g}: {why})")
            else:
                beta = b0
                logger.info(f"--ms2_tol_mz_beta auto: only {len(T):,} pairs (< {BETA_MIN_PAIRS:,}); "
                            f"instrument default beta {b0:g} ({why})")
        else:
            beta = float(tol_mz_beta)
        xs, ws, m_ref, L, rows = tolerance_curve_mz(resid, lint, T["mz"].to_numpy(), pred, wide_ppm, tol_cov, beta,
                                                    core_k=core_k)
        cols = ["intensity_bin", "mz_bin", "median_log10_intensity", "median_mz", "pairs", "window_ppm"]
    # (x knots, window at m_ref, m_ref, beta, floor, cap) -- what the per-peak matcher uses
    model.tol_curve = (xs, ws, m_ref, beta, TOL_MIN, L) if len(xs) >= 2 else None
    logger.info((f"--ms2_auto_calib: per-peak window {core_k:g} x narrow-component SD" if core_k > 0 else
                 f"--ms2_auto_calib: per-peak window keeping {tol_cov:.1%} of real matches")
                + (f", x (m/z / {m_ref:.0f})^{beta:g}" if beta else "") + ", by intensity bin "
                "(log10 intensity: window ppm): " + ", ".join(f"{x:.2f}: {w:.2f}" for x, w in zip(xs, ws)))
    if results_folder is not None:
        d = os.path.join(results_folder, "first_search")
        os.makedirs(d, exist_ok=True)
        pd.DataFrame(report, columns=["term", "heldout_robust_sd_ppm", "kept"]).to_csv(
            os.path.join(d, "ms2_calibration.tsv"), sep="\t", index=False)
        try:   # the calibration pairs, for offline tolerance analysis (~5 MB)
            T.assign(pred=pred, resid=resid).to_parquet(os.path.join(d, "ms2_calibration_pairs.parquet"), index=False)
        except Exception as e:  # pragma: no cover
            logger.warning(f"--ms2_auto_calib: could not save calibration pairs ({e})")
        pd.DataFrame(rows, columns=cols).to_csv(
            os.path.join(d, "ms2_tolerance_curve.tsv"), sep="\t", index=False)
        _plot(T, model, os.path.join(d, "ms2_calibration.png"))
        if model.tol_curve is not None:
            _plot_tol(resid, lint, xs, ws, os.path.join(d, "ms2_tolerance_curve.png"))
    return model
