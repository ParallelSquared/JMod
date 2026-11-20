#  Split-window search (--split_win).
#
#  A precursor's isotope envelope can straddle two adjacent DIA isolation
#  windows: with 2 Th windows the window holding M0 often isolates only M0 (or
#  M0+M1), and the rest of the envelope is fragmented in the next window up,
#  in the same cycle.  JMod normally searches a precursor only in the window
#  holding its M0, with a fragment-isotope template that assumes every
#  precursor isotope was isolated.
#
#  With --split_win, each MS2 scan (window A) is fitted jointly with the scan
#  of the window directly above it in the same cycle (window B):
#
#    * the two spectra are combined into one "joint spectrum": B's peaks have
#      their m/z multiplied by SCALE, which keeps ppm matching exact and puts
#      them far above any real fragment m/z, so A and B peaks never match each
#      other;
#    * a precursor with M0 in A gets one column whose template covers both
#      scans: in A the fragment isotopes allowed by the precursor isotopes A
#      isolated, in B those allowed by the isotopes B isolated (fragment
#      isotope k of fragment f, when precursor isotopes j in [a, b] are
#      isolated: L_fk * P(complement heavy count in [a-k, b-k]); L_fk is the
#      library's untruncated isotope pattern).  Its B part is only included
#      when B holds >= --split_min_frac of the precursor's isotope envelope.
#      So the precursor's coefficient is one value fitted to both scans;
#    * competitors are added so the joint fit is not biased: precursors with
#      M0 in the window below A whose upper part (>= split_min_frac) lies in A
#      ("satellites"), and the precursors with M0 in B (their own window-B
#      template).  Only the precursors with M0 in A are reported, so the
#      output keeps one row per precursor per scan, as before.
#
#  The isotope maths uses exact elemental compositions (C, H, N, O, S natural
#  abundances); other elements are treated as monoisotopic.

import re
import time
import numpy as np
import pandas as pd
from numba import njit

from src.logger import logger
from src.utils.parse_peptides import parse_peptide

ISO_DIFF = 1.0033548
NB = 10                 # isotopes tracked for precursor / complement envelopes
SCALE = 1000.0          # window-B m/z multiplier in the joint spectrum
UNSCALE_ABOVE = 2.0e4   # any m/z above this in a joint spectrum is a scaled window-B m/z
B_FLAG = np.int32(1 << 21)   # spare frag-code bit: peak predicted in window B

KIND_A = 0          # M0 in A, template in A only
KIND_AB = 1         # M0 in A, template in A and B (joint coefficient)
KIND_SAT = 2        # M0 in the window below A, its upper part in A (competitor)
KIND_UP = 3         # M0 in B, its own template in B (competitor)

_ABUND = {'C': (0.9893, 0.0107), 'H': (0.999885, 0.000115), 'N': (0.99636, 0.00364),
          'O': (0.99757, 0.00038, 0.00205), 'S': (0.9499, 0.0075, 0.0425, 0.0, 0.0001)}
_ELEMS = ('C', 'H', 'N', 'O', 'S')
_NTERM = re.compile(r'^((?:\([^)]*\))+)([A-Z])(.*)$')
_MAXN = (800, 1400, 300, 300, 60)


def _power_tables():
    tabs = []
    for e, mx in zip(_ELEMS, _MAXN):
        p = np.array(_ABUND[e])
        t = np.zeros((mx + 1, NB))
        t[0, 0] = 1.0
        for n in range(1, mx + 1):
            t[n] = np.convolve(t[n - 1], p)[:NB]
        tabs.append(t)
    return tabs


_POW = _power_tables()


@njit(nogil=True, cache=False)
def _env(c, pC, pH, pN, pO, pS, out):
    """Isotope distribution (truncated at NB, renormalised) of composition c[5] into out[NB]."""
    nb = out.shape[0]
    v = np.zeros(nb)
    w = np.zeros(nb)
    tmp = np.zeros(nb)
    n0 = min(max(c[0], 0), pC.shape[0] - 1)
    for k in range(nb):
        v[k] = pC[n0, k]
    for e in range(1, 5):
        if e == 1:
            n = min(max(c[1], 0), pH.shape[0] - 1)
            for k in range(nb):
                w[k] = pH[n, k]
        elif e == 2:
            n = min(max(c[2], 0), pN.shape[0] - 1)
            for k in range(nb):
                w[k] = pN[n, k]
        elif e == 3:
            n = min(max(c[3], 0), pO.shape[0] - 1)
            for k in range(nb):
                w[k] = pO[n, k]
        else:
            n = min(max(c[4], 0), pS.shape[0] - 1)
            for k in range(nb):
                w[k] = pS[n, k]
        for k in range(nb):
            s = 0.0
            for i in range(k + 1):
                s += v[i] * w[k - i]
            tmp[k] = s
        for k in range(nb):
            v[k] = tmp[k]
    tot = 0.0
    for k in range(nb):
        tot += v[k]
    for k in range(nb):
        out[k] = v[k] / tot if tot > 0 else 0.0


@njit(nogil=True, cache=False)
def _window_factors(comp_c, iso_k, ent, tauA, tauB, lib_int, pC, pH, pN, pO, pS, int_A, int_B, dst):
    """Per library peak: template intensity in the M0 window (A) and in the window above (B).
    tauX[e, j] = transmission of precursor isotope j of entry e in window X.  Fragment isotope k
    arises from precursor isotope j >= k with the complement carrying j-k heavy atoms, so
    int_X = lib_int * sum_j tauX[e, j] * P_complement(j - k)."""
    env = np.zeros(NB)
    for i in range(comp_c.shape[0]):
        _env(comp_c[i], pC, pH, pN, pO, pS, env)
        k = iso_k[i]
        e = ent[i]
        fa = 0.0
        fb = 0.0
        for j in range(k, NB):
            fa += tauA[e, j] * env[j - k]
            fb += tauB[e, j] * env[j - k]
        int_A[dst[i]] = lib_int[i] * fa
        int_B[dst[i]] = lib_int[i] * fb


@njit(nogil=True, cache=False)
def _prec_fracs(comp_p, tauA, tauB, pC, pH, pN, pO, pS, f_A, f_B):
    env = np.zeros(NB)
    for i in range(comp_p.shape[0]):
        _env(comp_p[i], pC, pH, pN, pO, pS, env)
        a = 0.0
        b = 0.0
        for j in range(NB):
            a += tauA[i, j] * env[j]
            b += tauB[i, j] * env[j]
        f_A[i] = a
        f_B[i] = b


def transmission(o, params):
    """Window transmission at offset o (Th) from the window centre.  params = (l, wl, h, wh):
    soft edges T = Phi((o - l)/wl) * Phi((h - o)/wh)."""
    from scipy.special import ndtr
    l, wl, h, wh = params
    return ndtr((o - l) / wl) * ndtr((h - o) / wh)


# ---------------------------------------------------------------------------
# Per-run transmission measurement (--split_transmission measure)
#
# Bright MS1 isotope clusters (M0, M1, M2 at one charge, z = 2 or 3; no M-1 peak; M1/M0 within
# 1.6x of a peptide of that mass).  In the MS2 scan of each window near a cluster (nearest in
# RT), the unfragmented precursor isotopologues survive with the same efficiency, so for two
# isotopologues r (reference) and p (probe):  (MS2_p / MS2_r) / (MS1_p / MS1_r) = T(o_p) / T(o_r),
# o = offset from that window's centre.  Cell medians over (o_r, o_p) are fitted with
# T = Phi((o - l)/wl) * Phi((h - o)/wh) without assuming where the flat top is, so a displaced
# passband is measured too.  MS2 vs MS1 m/z offset is estimated locally along the run.
# ---------------------------------------------------------------------------

@njit(nogil=True, cache=False)
def _clusters(mz, it, max_pk, tol):
    n = len(mz)
    out = np.zeros((4 * n + 1, 3))
    m = 0
    if n < 10:
        return out[:0]
    thr = np.sort(it)[max(0, n - max_pk)]
    for i in range(n):
        if it[i] < thr:
            continue
        for z in (2, 3):
            pk1 = -1
            pk2 = -1
            for dk in (1, 2):
                q = mz[i] + dk * ISO_DIFF / z
                j = np.searchsorted(mz, q)
                for k in (j - 1, j):
                    if 0 <= k < n and abs(mz[k] - q) / q < tol:
                        if dk == 1:
                            pk1 = k
                        else:
                            pk2 = k
            if pk1 < 0 or pk2 < 0:
                continue
            qm = mz[i] - ISO_DIFF / z
            jm = np.searchsorted(mz, qm)
            prev = False
            for k in (jm - 1, jm):
                if 0 <= k < n and abs(mz[k] - qm) / qm < tol and it[k] > 0.3 * it[i]:
                    prev = True
            if prev:
                continue
            exp1 = mz[i] * z * 0.000549
            r = it[pk1] / it[i]
            if r > 1.6 * exp1 or r < exp1 / 1.6:
                continue
            for pk in (pk1, pk2):
                out[m, 0] = mz[i]
                out[m, 1] = mz[pk]
                out[m, 2] = it[pk] / it[i]
                m += 1
    return out[:m]


@njit(nogil=True, cache=False)
def _nearest_int(mz, it, q, tol):
    j = np.searchsorted(mz, q)
    best = tol
    bi = 0.0
    for k in (j - 1, j):
        if 0 <= k < len(mz):
            d = abs(mz[k] - q) / q
            if d <= best:
                best = d
                bi = it[k]
    return bi


def measure_transmission(ms1scans, ms2scans, n_ms1=600, tol_ms1=5e-6, tol_ms2=6e-6, max_pk=400):
    """Fit this run's window transmission (see the block comment).  Returns
    (params (l, wl, h, wh) or None, info string)."""
    from scipy.optimize import least_squares
    from scipy.special import ndtr
    t0 = time.time()
    ms1 = sorted([s for s in ms1scans if s.mz is not None and len(s.mz) > 10], key=lambda s: s.RT)
    if len(ms1) < 50:
        return None, "too few MS1 scans"
    by_lo = {}
    for s in ms2scans:
        by_lo.setdefault((round(float(s.ms1window[0]), 3), round(float(s.ms1window[1]), 3)), []).append(s)
    wins = sorted(by_lo)
    w_lo = np.array([w[0] for w in wins]); w_hi = np.array([w[1] for w in wins])
    w_scans = [sorted(by_lo[w], key=lambda s: s.RT) for w in wins]
    w_rt = [np.array([s.RT for s in lst]) for lst in w_scans]

    def nearest_scan(w, rt):
        r = w_rt[w]
        j = int(np.searchsorted(r, rt))
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(r) and (best is None or abs(r[k] - rt) < abs(r[best] - rt)):
                best = k
        return w_scans[w][best] if best is not None else None

    sel = [ms1[i] for i in np.linspace(len(ms1) * 0.1, len(ms1) * 0.9, min(n_ms1, len(ms1))).astype(int)]
    # local MS2 - MS1 m/z offset along the run
    loc = []
    for s1 in sel:
        diffs = []
        mz1, it1 = np.asarray(s1.mz, np.float64), np.asarray(s1.intens, np.float64)
        for k in np.argsort(-it1)[:30]:
            x = mz1[k]
            w = int(np.searchsorted(w_lo, x, side='right')) - 1
            if w < 0 or x >= w_hi[w]:
                continue
            s2 = nearest_scan(w, s1.RT)
            if s2 is None or len(s2.mz) == 0:
                continue
            mz2 = np.asarray(s2.mz, np.float64)
            j = int(np.searchsorted(mz2, x))
            for kk in (j - 1, j):
                if 0 <= kk < len(mz2) and abs(mz2[kk] - x) / x < 30e-6:
                    diffs.append(mz2[kk] / x - 1)
        loc.append(np.median(diffs) if len(diffs) >= 5 else np.nan)
    loc = np.array(loc)
    if np.isfinite(loc).sum() < 10:
        return None, "could not estimate the MS2 vs MS1 m/z offset"
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        sm = np.array([np.nanmedian(loc[max(0, k - 7):k + 8]) for k in range(len(loc))])
    sm = np.where(np.isfinite(sm), sm, np.nanmedian(loc))

    samples = []
    floors = {}
    for s1, sh in zip(sel, sm):
        mz1, it1 = np.asarray(s1.mz, np.float64), np.asarray(s1.intens, np.float64)
        cl = _clusters(mz1, it1, max_pk, tol_ms1)
        if len(cl) == 0:
            continue
        for xi, xj, r1 in cl:
            w0 = int(np.searchsorted(w_lo, xi - 1.8)) - 1
            for w in range(max(0, w0), len(w_lo)):
                if w_lo[w] > xj + 1.8:
                    break
                if w_hi[w] < xi - 1.8:
                    continue
                s2 = nearest_scan(w, s1.RT)
                if s2 is None or len(s2.mz) == 0:
                    continue
                c = 0.5 * (w_lo[w] + w_hi[w])
                oi, oj = xi - c, xj - c
                if abs(oi) > 1.0 and abs(oj) > 1.0:
                    continue
                mz2 = np.asarray(s2.mz, np.float64); it2 = np.asarray(s2.intens, np.float64)
                fl = floors.get(id(s2))
                if fl is None:
                    fl = float(np.quantile(it2, 0.05)); floors[id(s2)] = fl
                Ii = _nearest_int(mz2, it2, xi * (1 + sh), tol_ms2)
                Ij = _nearest_int(mz2, it2, xj * (1 + sh), tol_ms2)
                if abs(oi) <= 1.0 and Ii > 0 and Ii * r1 > 20 * fl:
                    samples.append((oj, (Ij / Ii) / r1, oi))
                if abs(oj) <= 1.0 and Ij > 0 and Ij / r1 > 20 * fl:
                    samples.append((oi, (Ii / Ij) * r1, oj))
    if len(samples) < 2000:
        return None, f"only {len(samples)} isotopologue ratios"
    d = np.array(samples)
    key = np.round(d[:, 2] / 0.1).astype(np.int64) * 1000 + np.round(d[:, 0] / 0.05).astype(np.int64)
    order = np.argsort(key, kind='stable')
    ks, starts, cnt = np.unique(key[order], return_index=True, return_counts=True)
    keep = cnt >= 25
    med, ro, po = [], [], []
    for st, c_ in zip(starts[keep], cnt[keep]):
        blk = d[order[st:st + c_]]
        med.append(np.median(np.clip(blk[:, 1], 0, 5))); ro.append(np.median(blk[:, 2])); po.append(np.median(blk[:, 0]))
    med, ro, po, nn = np.array(med), np.array(ro), np.array(po), cnt[keep].astype(float)
    if len(med) < 60:
        return None, f"only {len(med)} offset cells with >= 25 ratios"
    eps = 0.02
    T = lambda p, o: ndtr((o - p[0]) / p[1]) * ndtr((p[2] - o) / p[3])

    def resid(p):
        return (np.log(med + eps) - np.log(T(p, po) + eps) + np.log(T(p, ro) + eps)) * np.sqrt(nn)
    best = None
    for l0 in (-1.1, -0.8, -0.5):
        for h0 in (0.8, 1.0, 1.2):
            f = least_squares(resid, [l0, 0.1, h0, 0.1], bounds=([-1.6, 0.01, 0.3, 0.01], [-0.3, 0.6, 1.6, 0.6]),
                              loss='soft_l1')
            if best is None or f.cost < best.cost:
                best = f
    p = tuple(float(x) for x in best.x)
    fit_err = float(np.median(np.abs(np.log(med + eps) - np.log((T(p, po) + eps) / (T(p, ro) + eps)))))
    info = (f"low edge {p[0]:+.3f} Th (width {p[1]:.3f}), high edge {p[2]:+.3f} Th (width {p[3]:.3f}) from the window "
            f"centre; {len(d):,} isotopologue ratios, {len(med)} cells, median |log error| {fit_err:.2f}, {time.time() - t0:.0f}s")
    if fit_err > 0.7 or p[2] - p[0] < 1.0:
        return None, "fit rejected: " + info
    return p, info


class SplitWindowTemplates:
    """Per-run split-window data: per library peak the window-A and window-B template
    intensities, per entry the isolated envelope fractions and window indices."""

    def __init__(self, int_A, int_B, f_A, f_B, has_B, win_A, win_B, grid_lo, grid_hi, codes, min_frac):
        self.int_A = int_A
        self.int_B = int_B
        self.f_A = f_A
        self.f_B = f_B
        self.has_B = has_B
        self.win_A = win_A
        self.win_B = win_B
        self.grid_lo = grid_lo
        self.grid_hi = grid_hi
        self.codes = codes
        self.min_frac = min_frac
        self.upper = {}          # MS2 scan_num -> spectrum of the window directly above, same cycle
        self.scan_grid = {}      # MS2 scan_num -> index of its window in the grid

    def grid_index(self, lo, hi):
        i = int(np.searchsorted(self.grid_lo, lo - 0.01))
        if i < len(self.grid_lo) and abs(self.grid_lo[i] - lo) < 0.01 and abs(self.grid_hi[i] - hi) < 0.01:
            return i
        return -1


def window_grid(ms2scans):
    """Unique isolation windows (lo, hi), sorted by lo.  Returns None when windows overlap."""
    w = np.unique(np.round(np.array([s.ms1window for s in ms2scans], dtype=np.float64), 3), axis=0)
    w = w[np.argsort(w[:, 0])]
    if len(w) > 1 and np.any(w[1:, 0] < w[:-1, 1] - 0.05):
        return None
    return w


def _residue_vectors(mod_seqs, tag):
    """Per entry: (n_res, 5) per-residue C,H,N,O,S counts with mods/tags folded in."""
    from src.iso_functions import _residue_comp, _hashable_channel_comps
    tag_name = tag.name if tag is not None else None
    cc = _hashable_channel_comps(tag)
    cache = {}

    def rv(res):
        v = cache.get(res)
        if v is None:
            r = res
            m = _NTERM.match(r)
            if m:   # N-terminal mod written before the first residue: fold it onto that residue
                r = m.group(2) + m.group(1) + m.group(3)
            comp = _residue_comp(r, tag_name, cc)
            v = np.array([comp.get(e, 0) for e in _ELEMS], dtype=np.int32)
            cache[res] = v
        return v

    for ms in mod_seqs:
        yield np.array([rv(r) for r in parse_peptide(ms)], dtype=np.int32)


def build_templates(library, rt_mz, ms2scans, ms1scans, tag, min_frac, trans=None):
    """Build the split-window templates for this run.  Returns None (split search off) when
    the run's windows overlap or the library has no isotope expansion."""
    t0 = time.time()
    grid = window_grid(ms2scans)
    if grid is None:
        logger.warning("--split_win: isolation windows overlap; split-window search is only "
                       "implemented for non-overlapping windows. Running without it.")
        return None
    if getattr(library, 'spectrum_perm', None) is not None or library.frag_names_data is None:
        logger.warning("--split_win needs --iso (isotope-expanded library). Running without it.")
        return None
    lo, hi = grid[:, 0], grid[:, 1]
    n = len(library.mod_seq)
    mz0 = np.asarray(rt_mz[:n, 1], dtype=np.float64)
    z = np.asarray(library.prec_z, dtype=np.float64)[:n]
    # window holding M0 (non-overlapping grid)
    wa = np.searchsorted(lo, mz0, side='right') - 1
    ok = (wa >= 0) & (mz0 < hi[np.clip(wa, 0, len(hi) - 1)])
    wa = np.where(ok, wa, -1)
    # window directly above (adjacent)
    wb = np.full(n, -1)
    nxt = np.clip(wa + 1, 0, len(lo) - 1)
    adj = ok & (wa + 1 < len(lo)) & (np.abs(lo[nxt] - hi[np.clip(wa, 0, len(hi) - 1)]) < 0.05)
    wb[adj] = nxt[adj]
    sp = ISO_DIFF / z
    iso_mz = mz0[:, None] + np.arange(NB)[None, :] * sp[:, None]          # (n, NB)
    waC, wbC = np.clip(wa, 0, len(hi) - 1), np.clip(wb, 0, len(hi) - 1)
    if trans is None:
        # nominal box: isotope j isolated when lo <= m/z < hi
        tauA = ((iso_mz >= lo[waC][:, None]) & (iso_mz < hi[waC][:, None])).astype(np.float64)
        tauB = ((iso_mz >= lo[wbC][:, None]) & (iso_mz < hi[wbC][:, None])).astype(np.float64)
    else:
        # measured soft edges, offsets from each window's centre
        cA = 0.5 * (lo[waC] + hi[waC]); cB = 0.5 * (lo[wbC] + hi[wbC])
        tauA = transmission(iso_mz - cA[:, None], trans)
        tauB = transmission(iso_mz - cB[:, None], trans)
    tauA[~ok, :] = 1.0          # outside every window: the plain library template is kept (set below)
    tauB[wb < 0] = 0.0

    so, sl = library.spectrum_offsets, library.spectrum_lengths
    lib_int_all = np.asarray(library.spectrum_int, dtype=np.float64)
    codes_all = np.asarray(library.frag_names_data, dtype=np.int32)
    int_A = np.zeros(len(lib_int_all), dtype=np.float32)
    int_B = np.zeros(len(lib_int_all), dtype=np.float32)
    comp_p = np.zeros((n, 5), dtype=np.int64)

    ion = (codes_all >> 0) & 0x7
    idx = (codes_all >> 3) & 0xFF
    loss = (codes_all >> 11) & 0x7
    isok = ((codes_all >> 17) & 0xF).astype(np.int64)
    LOSS = {0: np.zeros(5, np.int32), 1: np.array([0, 2, 0, 1, 0], np.int32), 2: np.array([0, 3, 1, 0, 0], np.int32),
            3: np.array([0, 3, 0, 4, 0], np.int32)}
    loss_vec = np.stack([LOSS.get(i, LOSS[0]) for i in range(8)])
    H2O = np.array([0, 2, 0, 1, 0], np.int32)
    CO = np.array([1, 0, 0, 1, 0], np.int32)

    CH = 20000
    buf_c, buf_k, buf_e, buf_i, buf_d = [], [], [], [], []
    n_buf = 0
    n_unk = 0

    def flush():
        if not buf_c:
            return
        _window_factors(np.vstack(buf_c).astype(np.int64), np.concatenate(buf_k), np.concatenate(buf_e),
                        tauA, tauB, np.concatenate(buf_i), *_POW, int_A, int_B, np.concatenate(buf_d))
        buf_c.clear(); buf_k.clear(); buf_e.clear(); buf_i.clear(); buf_d.clear()

    for e, R in enumerate(_residue_vectors(library.mod_seq[:n], tag)):
        prec = R.sum(0) + H2O
        comp_p[e] = prec
        s, L = int(so[e]), int(sl[e])
        if L == 0:
            continue
        sl_ = slice(s, s + L)
        it, ix = ion[sl_], idx[sl_].astype(np.int64)
        nres = len(R)
        cumb = np.cumsum(R, 0)
        cumy = np.cumsum(R[::-1], 0) + H2O
        ixc = np.clip(ix - 1, 0, nres - 1)
        frag = np.where((it == 0)[:, None], cumb[ixc], np.where((it == 1)[:, None], cumy[ixc], cumb[ixc]))
        frag = frag - CO[None, :] * (it == 2)[:, None]          # a_k = b_k - CO
        n_unk += int(((it != 0) & (it != 1) & (it != 2)).sum())
        frag = frag - loss_vec[loss[sl_]]
        buf_c.append(prec[None, :] - frag)
        buf_k.append(isok[sl_])
        buf_e.append(np.full(L, e, dtype=np.int64))
        buf_i.append(lib_int_all[sl_])
        buf_d.append(np.arange(s, s + L, dtype=np.int64))
        n_buf += 1
        if n_buf >= CH:
            flush()
            n_buf = 0
    flush()

    f_A = np.zeros(n)
    f_B = np.zeros(n)
    _prec_fracs(comp_p, tauA, tauB, *_POW, f_A, f_B)
    has_B = (wb >= 0) & (f_B >= min_frac)
    # entries outside every window keep the plain library template
    for e in np.where(~ok)[0]:
        s, L = int(so[e]), int(sl[e])
        int_A[s:s + L] = lib_int_all[s:s + L]
    ctx = SplitWindowTemplates(int_A, int_B, f_A.astype(np.float32), f_B.astype(np.float32), has_B,
                               wa.astype(np.int32), wb.astype(np.int32), lo, hi, codes_all, min_frac)
    # targets (a timePlex library is not laid out targets-then-decoys)
    _dec = getattr(library, 'is_decoy', None)
    tg = ~np.asarray(_dec, dtype=bool) if _dec is not None else np.arange(n) < library.n_targets
    logger.info(f"--split_win: {len(grid)} windows ({'measured' if trans is not None else 'box'} transmission); templates for {n:,} entries in {time.time() - t0:.0f}s. "
                f"Targets: mean envelope fraction isolated in the M0 window {f_A[tg & ok].mean():.3f}; "
                f"{100 * has_B[tg].mean():.1f}% have >= {min_frac:g} of it in the window above"
                + (f"; {n_unk} non-b/y peaks treated as b" if n_unk else ""))
    return ctx


def attach_neighbours(ctx, ms2scans, max_dt_s):
    """MS2 scan_num -> the scan of the window directly above, nearest in RT, when it was
    acquired within *max_dt_s* seconds.  Methods may interleave windows (e.g. two sweeps
    per cycle), so the window above is not always acquired next to this one; a shared
    coefficient is only sound when the two scans are (near-)simultaneous."""
    by_lo = {}
    for s in ms2scans:
        lo, hi = float(s.ms1window[0]), float(s.ms1window[1])
        by_lo.setdefault(round(lo, 2), []).append(s)
        ctx.scan_grid[s.scan_num] = ctx.grid_index(round(lo, 3), round(hi, 3))
    lookup = {}
    for k, lst in by_lo.items():
        lst.sort(key=lambda x: x.RT)
        lookup[k] = (np.array([x.RT for x in lst], dtype=np.float64), lst)
    n_pair = n_far = 0
    max_dt = max_dt_s / 60.0     # spectrum RT is in minutes
    for s in ms2scans:
        up = lookup.get(round(float(s.ms1window[1]), 2))
        if up is None:
            continue
        rts, lst = up
        j = int(np.searchsorted(rts, s.RT))
        best, bd = None, np.inf
        for k in (j - 1, j):
            if 0 <= k < len(rts) and abs(rts[k] - s.RT) < bd:
                best, bd = lst[k], abs(rts[k] - s.RT)
        if best is not None and bd <= max_dt:
            ctx.upper[s.scan_num] = best
            n_pair += 1
        elif best is not None:
            n_far += 1
    logger.info(f"--split_win: {n_pair:,} of {len(ms2scans):,} MS2 scans have the window above acquired within "
                f"{max_dt_s:g} s (joint fit); {n_far:,} have it further away (fitted alone, with "
                f"window-truncated templates)")


@njit(nogil=True, cache=False)
def build_joint_library(cand, kind, spec_mz, int_A, int_B, so, sl, codes, top_n, scale, b_flag):
    """Per-candidate template spectra for the joint (A + scaled B) spectrum.
    Returns flat mz/int/code arrays, per-candidate offsets/lengths (int64/int32) and top-N
    (local indices), laid out like the library backing arrays."""
    n = cand.shape[0]
    lens = np.zeros(n, dtype=np.int32)
    for i in range(n):
        c = cand[i]
        s = so[c]
        L = sl[c]
        cnt = 0
        for k in range(L):
            if kind[i] == 0 or kind[i] == 1 or kind[i] == 3:
                if int_A[s + k] > 0.0:
                    cnt += 1
            if kind[i] == 1 or kind[i] == 2:
                if int_B[s + k] > 0.0:
                    cnt += 1
        lens[i] = cnt
    offs = np.zeros(n, dtype=np.int64)
    tot = 0
    for i in range(n):
        offs[i] = tot
        tot += lens[i]
    mz = np.empty(tot, dtype=np.float64)
    it = np.empty(tot, dtype=np.float64)
    cd = np.empty(tot, dtype=np.int32)
    for i in range(n):
        c = cand[i]
        s = so[c]
        L = sl[c]
        p = offs[i]
        kd = kind[i]
        if kd == 0 or kd == 1 or kd == 3:
            f = scale if kd == 3 else 1.0
            for k in range(L):
                if int_A[s + k] > 0.0:
                    mz[p] = spec_mz[s + k] * f
                    it[p] = int_A[s + k]
                    cd[p] = codes[s + k]
                    p += 1
        if kd == 1 or kd == 2:
            f = scale if kd == 1 else 1.0
            for k in range(L):
                if int_B[s + k] > 0.0:
                    mz[p] = spec_mz[s + k] * f
                    it[p] = int_B[s + k]
                    cd[p] = codes[s + k] | b_flag
                    p += 1
    tn_len = np.zeros(n, dtype=np.int32)
    for i in range(n):
        tn_len[i] = min(top_n, lens[i])
    tn_off = np.zeros(n, dtype=np.int64)
    t = 0
    for i in range(n):
        tn_off[i] = t
        t += tn_len[i]
    tn = np.empty(t, dtype=np.int32)
    for i in range(n):
        o = offs[i]
        L = lens[i]
        if L == 0:
            continue
        order = np.argsort(-it[o:o + L])
        for k in range(tn_len[i]):
            tn[tn_off[i] + k] = order[k]
    return mz, it, cd, offs, lens, tn, tn_off, tn_len


def gather_candidates(ctx, query, a_mz, b_mz, lo_A, hi_A, lo_B, hi_B, scan_grid_idx, is_decoy):
    """Candidate library indices and kinds for one joint fit.
    query(dia_mz, win_lo, win_hi) -> global indices (fragment index or m/z+RT fallback).
    is_decoy: the library's per-entry decoy flags (timePlex libraries are not laid out
    targets-then-decoys, so an index threshold would not do).
    Returns (target_idx, target_kind, decoy_idx, decoy_kind)."""
    has_B, win_B = ctx.has_B, ctx.win_B
    q_A = np.asarray(query(a_mz, lo_A, hi_A), dtype=np.int64)
    parts = [q_A]
    if b_mz is not None:
        q_BA = np.asarray(query(b_mz, lo_A, hi_A), dtype=np.int64)
        parts.append(q_BA[has_B[q_BA]])
    prim = np.unique(np.concatenate(parts)) if len(parts) > 1 else np.unique(q_A)
    kprim = np.where(has_B[prim] & (b_mz is not None), KIND_AB, KIND_A).astype(np.int8)
    sat = np.empty(0, np.int64)
    if scan_grid_idx >= 1:
        lo_Z = ctx.grid_lo[scan_grid_idx - 1]
        q_Z = np.asarray(query(a_mz, lo_Z, lo_A), dtype=np.int64)
        q_Z = q_Z[has_B[q_Z] & (win_B[q_Z] == scan_grid_idx)]
        sat = np.setdiff1d(q_Z, prim)
    up = np.empty(0, np.int64)
    if b_mz is not None:
        q_B = np.asarray(query(b_mz, lo_B, hi_B), dtype=np.int64)
        up = np.setdiff1d(np.setdiff1d(q_B, prim), sat)
    idx = np.concatenate([prim, sat, up])
    kind = np.concatenate([kprim, np.full(len(sat), KIND_SAT, np.int8), np.full(len(up), KIND_UP, np.int8)])
    t = ~is_decoy[idx]
    return idx[t], kind[t], idx[~t], kind[~t]


def unscale_mz(a):
    a = np.asarray(a, dtype=np.float64)
    return np.where(a > UNSCALE_ABOVE, a / SCALE, a)


# ---------------------------------------------------------------------------
# Reporting: the MS2 refits of a split-window search
#
# The search-time coefficient is fitted to both windows, so it estimates the whole precursor.
# The refits made afterwards (coeff_ChannelUnique, the common-apex and area coefficients) read
# the precursor's own window only (ms2_unique_quant.own_window_fragments), with that window's
# template renormalised to sum 1: they estimate the part of the precursor its own window
# isolated, f_A of it.  f_A differs between precursors, and between the tag channels of one
# precursor, which sit at different places in their windows, so a ratio between channels is off
# by the ratio of their f_A.  scale_own_window_quant divides those columns by f_A.
#
# Measured on Astral runs with 2 Th windows.  Slope of log2(coeff_ChannelUnique / reference) on
# log2 f_A (0: whole precursor, 1: own window only): label-free, against the MS1 area, 1.2
# (search-time coefficient 0.0); 9-plex x 3 time channels, human log2 ratios between tag channels
# against the log2 ratio of their f_A, 0.9 (search-time coefficient -0.3).  Dividing by f_A, on
# that 9-plex run with known yeast ratios (pairs of channels whose f_A differ by more than
# 0.3 log2): robust SD of the human ratios 2.08 -> 1.78, median absolute error of the yeast
# ratios 1.72 -> 1.53 (a search without --split_win: 1.92 and 1.61 on the same pairs).
#
# The floor: a share below OWN_SHARE_FLOOR is divided by the floor.  A small share is the least
# certain (it hangs on where an isotope sits on a window edge) and dividing by it multiplies the
# noise of a weak own-window signal.  Label-free, floors from 0.1 to 0.3 give the same agreement
# with MS1 (few precursors are below 0.3); on a tagged single-channel run 0.3 is better than 0.1,
# because there the refits of the lowest shares are not as low as the share predicts.
# ---------------------------------------------------------------------------

OWN_SHARE_COLUMN = "split_own_frac"
OWN_WINDOW_QUANT = ("coeff_ChannelUnique", "coeff_ChannelUnique_CommonApex", "coeff_ChannelUnique_Area",
                    "coeff_CommonApex", "coeff_Area")
OWN_SHARE_FLOOR = 0.3


def own_window_share(mod_seqs, z, mz, tag, grid, trans=None):
    """f_A of each precursor: the share of its isotope envelope that the window holding its M0 isolates.

    *mod_seqs*, *z*, *mz*: the precursors (modified sequence as searched, with the tag; charge;
    monoisotopic m/z).  *grid*: the run's isolation windows, (n, 2) low and high edge sorted by
    the low edge (window_grid).  *trans*: the measured transmission (measure_transmission), or
    None for the nominal box.  The same quantity as SplitWindowTemplates.f_A, which the search
    builds per library entry; this one starts from reported rows.  NaN for a precursor outside
    every window.
    """
    lo = np.asarray(grid[:, 0], dtype=np.float64)
    hi = np.asarray(grid[:, 1], dtype=np.float64)
    mz0 = np.asarray(mz, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n = len(mz0)
    if n == 0:
        return np.zeros(0)
    wa = np.searchsorted(lo, mz0, side='right') - 1
    wa_c = np.clip(wa, 0, len(hi) - 1)
    ok = (wa >= 0) & (mz0 < hi[wa_c]) & (z > 0)
    iso_mz = mz0[:, None] + np.arange(NB)[None, :] * (ISO_DIFF / np.where(z > 0, z, 1.0))[:, None]
    if trans is None:
        tau = ((iso_mz >= lo[wa_c][:, None]) & (iso_mz < hi[wa_c][:, None])).astype(np.float64)
    else:
        tau = transmission(iso_mz - (0.5 * (lo[wa_c] + hi[wa_c]))[:, None], trans)
    h2o = np.array([0, 2, 0, 1, 0], dtype=np.int64)
    comp = np.zeros((n, 5), dtype=np.int64)
    for e, R in enumerate(_residue_vectors(mod_seqs, tag)):
        comp[e] = R.sum(0) + h2o
    f_A, f_B = np.zeros(n), np.zeros(n)
    _prec_fracs(comp, np.ascontiguousarray(tau), np.zeros_like(tau), *_POW, f_A, f_B)
    f_A[~ok] = np.nan
    return f_A


def scale_own_window_quant(df, tag, grid, trans=None, columns=OWN_WINDOW_QUANT, floor=OWN_SHARE_FLOOR,
                           inplace=False):
    """Put the own-window MS2 refits of a split-window search on the whole precursor.

    Divides each of *columns* that *df* has by the row's f_A (own_window_share, from the row's
    seq, z and mz), and adds OWN_SHARE_COLUMN, the share divided by: f_A clipped to
    [*floor*, 1], and 1 for a row outside every window.  A column times OWN_SHARE_COLUMN is the
    refit's own-window value.  Returns (frame, number of rows divided by less than 1): a new
    frame, or *df* itself when *inplace* (the reporting step's frame is large) or when it has
    none of the columns.
    """
    cols = [c for c in columns if c in df.columns]
    if not cols or not len(df):
        return df, 0
    key = pd.DataFrame({"seq": df["seq"].astype(str).to_numpy(),
                        "z": pd.to_numeric(df["z"], errors="coerce").to_numpy(float),
                        "mz": pd.to_numeric(df["mz"], errors="coerce").to_numpy(float)})
    u = key.drop_duplicates().reset_index(drop=True)
    u["__u"] = np.arange(len(u))
    code = key.merge(u, on=["seq", "z", "mz"], how="left")["__u"].to_numpy()
    share = own_window_share(u["seq"].tolist(), u["z"].to_numpy(float), u["mz"].to_numpy(float), tag, grid, trans)[code]
    div = np.where(np.isfinite(share), np.clip(share, floor, 1.0), 1.0)
    if not inplace:
        df = df.copy()
    df[OWN_SHARE_COLUMN] = div.astype(np.float32)
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) / div
    return df, int((div < 1.0).sum())
