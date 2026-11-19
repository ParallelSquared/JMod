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

Offline (JD0483, tP_decoy+sibling base 148,924 IDs @1%, Arabidopsis FDP 0.44%): own-apex MS1 154,310 (0.41%); both
groups 155,833 (0.38%), true-1% IDs 165,204 -> 173,290; tP_decoy rate and Human-only-channel yeast unchanged. The MS2
part of the implied-RT group alone is null (+0.1%); its value is MS1 at the implied RT.
Rows without a measurement get sentinels (the scorer zero-fills NaN, so explicit values).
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
W_C, W_F0, W_F1, W_P = 0.06, 0.15, 0.30, 0.15
IMPLIED_SENTINELS = {"xt_drt": 9.0, "xt_drt_abs": 9.0, "xt_imp_prom": -10.0, "xt_imp_cos": -1.0,
                     "xt_imp_nfrag": -1.0, "xt_imp_corr": -2.0, "xt_imp_apexoff": 9.0, "xt_imp_ms1_prom": -10.0,
                     "xt_imp_ms1_corr": -2.0}
APEX_SENTINELS = {"xo_ms1_prom": -10.0, "xo_ms1_corr": -2.0}
IMPLIED_RT_FEATURES = tuple(IMPLIED_SENTINELS)
MS1_APEX_FEATURES = tuple(APEX_SENTINELS)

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


def _context(fdx, spectra, frag_mz, frag_int, ppm, calib_rows, ms1_cap_ppm=None):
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
    return dict(ms2=ms2, ms1=ms1, win_idx=win_idx, win_rt=win_rt, row_win=row_win, m1rt=np.array([s.RT for s in ms1]),
                mz=mz, fmz=frag_mz, fint=frag_int, ppm=float(ppm), off=off, tol=tol, extract=_extract_fast)


def _measure(i, c, ms2_feats=True):
    """MS2 projection + MS1 M0 evidence around RT ``c`` in row i's own window. Keys use the xt_imp_ names."""
    g = _G
    out = {}
    rts = g["win_rt"][g["row_win"][i]]; idx = g["win_idx"][g["row_win"][i]]
    a, b = np.searchsorted(rts, c - W_F1), np.searchsorted(rts, c + W_F1)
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
    C = np.abs(dt) <= W_C; F = (np.abs(dt) >= W_F0) & (np.abs(dt) <= W_F1); P = np.abs(dt) <= W_P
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
    a1, b1 = np.searchsorted(m1rt, c - W_F1), np.searchsorted(m1rt, c + W_F1)
    if b1 - a1 >= 5:
        cm = g["mz"][i] * (1 + g["off"] * 1e-6); tol = g["tol"]
        m0 = np.zeros(b1 - a1)
        for k, s in enumerate(g["ms1"][a1:b1]):
            lo, hi = np.searchsorted(s.mz, cm * (1 - tol * 1e-6)), np.searchsorted(s.mz, cm * (1 + tol * 1e-6))
            if hi > lo:
                m0[k] = float(s.intens[lo:hi].max())
        d1 = m1rt[a1:b1] - c
        C1 = np.abs(d1) <= W_C; F1 = (np.abs(d1) >= W_F0) & (np.abs(d1) <= W_F1); P1 = np.abs(d1) <= W_P
        if C1.any() and F1.any():
            out["xt_imp_ms1_prom"] = float(np.log2((m0[C1].max() + 1) / (np.median(m0[F1]) + 1)))
        if P1.sum() >= 3:
            v = _corr(m0[P1], np.interp(d1[P1], dt, p))
            if np.isfinite(v):
                out["xt_imp_ms1_corr"] = v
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


def ms1_apex_features(fdx, spectra, frag_mz, frag_int, ppm, nproc=1, ms1_cap_ppm=None):
    """xo_ms1_prom / xo_ms1_corr at every row's own apex (column ``rt``)."""
    dec = fdx["is_decoy"].to_numpy().astype(bool)
    coeff = pd.to_numeric(fdx["coeff"], errors="coerce").fillna(0).to_numpy()
    t = np.flatnonzero(~dec)
    calib = t[coeff[t] >= np.quantile(coeff[t], 0.8)] if len(t) else t
    _G.clear(); _G.update(_context(fdx, spectra, frag_mz, frag_int, ppm, calib, ms1_cap_ppm))
    rt = pd.to_numeric(fdx["rt"], errors="coerce").to_numpy()
    rows = np.flatnonzero(np.isfinite(rt))
    r = _run(rows, rt[rows], False, ["xt_imp_ms1_prom", "xt_imp_ms1_corr"], len(fdx), nproc)
    out = pd.DataFrame({"xo_ms1_prom": r["xt_imp_ms1_prom"], "xo_ms1_corr": r["xt_imp_ms1_corr"]}, index=fdx.index)
    for f, s in APEX_SENTINELS.items():
        out[f] = out[f].fillna(s)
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


def implied_rt_features(fdx, ph, spectra, frag_mz, frag_int, ppm, nproc=1, ms1_cap_ppm=None):
    """IMPLIED_RT_FEATURES aligned with ``fdx`` (needs first-pass PredVal / Qvalue)."""
    err = pd.to_numeric(fdx["rt_error"], errors="coerce").to_numpy()
    rt = pd.to_numeric(fdx["rt"], errors="coerce").to_numpy()
    dec = fdx["is_decoy"].to_numpy().astype(bool)
    q = pd.to_numeric(fdx["Qvalue"], errors="coerce").to_numpy()
    med = implied_rt(fdx, ph)
    drt = err - med
    implied = (rt - err) + med
    has = np.isfinite(implied)
    _G.clear(); _G.update(_context(fdx, spectra, frag_mz, frag_int, ppm, np.flatnonzero(~ph & ~dec & (q < 0.01)),
                                    ms1_cap_ppm))
    keys = [f for f in IMPLIED_RT_FEATURES if f.startswith("xt_imp")]
    rows = np.flatnonzero(has)
    r = _run(rows, implied[rows], True, keys, len(fdx), nproc)
    out = pd.DataFrame({"xt_drt": drt, "xt_drt_abs": np.abs(drt), **r}, index=fdx.index)
    for f, s in IMPLIED_SENTINELS.items():
        out[f] = out[f].fillna(s)
    t = ~dec
    logger.info(f"--implied_rt_features: {has.sum():,} rows with a confident sibling (real targets "
                f"{has[~ph & t].mean():.3f}, real decoys {has[~ph & dec].mean() if (~ph & dec).any() else 0:.3f}, "
                f"tP_decoy targets {has[ph & t].mean() if (ph & t).any() else 0:.3f}); MS1 offset {_G['off']:+.2f} ppm, "
                f"window +-{_G['tol']:.2f} ppm")
    _G.clear()
    return out
