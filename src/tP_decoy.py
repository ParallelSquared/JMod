"""
tP_decoy time channel (``--tP_decoy_channel``, timePlex only).

The search adds one extra time channel, one local channel spacing BEFORE time channel 0
(channel 0's RT curve minus the local ch0->ch1 gap), searched with the same library and
channel 0's window. Nothing elutes there, so every tP_decoy hit is false. tP_decoy rows:

  * never act as siblings of real rows in any cross-channel feature;
  * see the real rows a real row would see: a real row has every OTHER real time channel
    of its precursor as siblings, so a tP_decoy row imitates the precursor's weakest real time
    channel (of the same label) and sees all real rows except that one -- its sibling count
    therefore always matches a real row's;
  * are training NEGATIVES in score_precursors and are excluded from the q-value, which is
    computed over the real channels only;
  * are dropped right after scoring, after the tP_decoy rate is logged: the share of tP_decoy
    rows of in-sample precursors that clear the 1% score cut, i.e. how often a precursor
    present in other channels but absent here is still called.

Validated offline on JD0483 (timePlex x3 LF; Human-only channel 0; Arabidopsis entrapment):
without tP_decoy negatives the cross-channel features called ~15% of absent-here precursors
(tP_decoy 15.6%, Human-only channel 14.2%); with them, production features drop to baseline
and the sibling-hit features (``--sibling_scores``) add +10.5% IDs at ~3-7% residual.
"""
import json
import os

import numpy as np
import pandas as pd

try:
    from src import config
    from src.logger import logger
except Exception:  # pragma: no cover
    import config  # type: ignore
    import logging
    logger = logging.getLogger(__name__)


def tP_decoy_tc():
    """Index of the tP_decoy time channel, or None when it is off."""
    on = bool(getattr(config.args, "tP_decoy_channel", False))
    if not (on and getattr(config.args, "timeplex", False)):
        return None
    return int(getattr(config.args, "num_timeplex", 0))


def tP_decoy_weight():
    """Training weight of one tP_decoy target row. Default ('auto'): the number of real time channels, so the single
    decoy channel carries the same share of the training as in any plex -- with one row one vote it would have a
    third of the say in a 3-timePlex and a tenth in a 10-timePlex. ``--tP_decoy_weight X`` sets it; 1 is one row one
    vote, the behaviour before 11/28/2026."""
    v = getattr(config.args, "tP_decoy_weight", "auto")
    try:
        w = float(v)
    except (TypeError, ValueError):
        w = float(getattr(config.args, "num_timeplex", 1) or 1)
    return w if np.isfinite(w) and w > 0 else 1.0


def place_tP_decoy_channel(per_ch, boundary, sigmas, mean=False):
    """Append the tP_decoy time channel to the per-channel search RTs (entries x real channels) and to the per-channel
    RT windows / RT spreads (lists, or None/empty when not in use). ``mean=False`` (--tP_decoy_placement ch0): channel
    0's RT minus the ch0->ch1 gap, channel 0's window and spread. ``mean=True``: channel 0's RT minus the mean gap
    between adjacent real channels, the real channels' mean window and mean spread. Returns (per_ch, gap, boundary,
    sigmas)."""
    per_ch = np.asarray(per_ch, dtype=float)
    k = per_ch.shape[1]
    gap = (per_ch[:, k - 1] - per_ch[:, 0]) / (k - 1) if mean else per_ch[:, 1] - per_ch[:, 0]
    pick = (lambda v: float(np.nanmean(np.asarray(v, dtype=float)))) if mean else (lambda v: v[0])
    boundary = list(boundary) + [pick(boundary)] if boundary else boundary
    sigmas = list(sigmas) + [pick(sigmas)] if sigmas else sigmas
    return np.column_stack([per_ch, per_ch[:, 0] - gap]), gap, boundary, sigmas


def tP_decoy_mask(df):
    """Boolean array: rows in the tP_decoy time channel."""
    tc = tP_decoy_tc()
    if tc is None or "time_channel" not in df.columns:
        return np.zeros(len(df), dtype=bool)
    return pd.to_numeric(df["time_channel"], errors="coerce").to_numpy() == tc


def excluded_real_row(df, ph, weight_col="coeff"):
    """For each tP_decoy row, the positional index of the real row it does NOT see (the weakest
    real time channel of the same label), or -1 when the precursor has no real row of that label.
    Rows are matched on (untag_prec, is_decoy) for the precursor and ``seq`` for the label."""
    n = len(df)
    out = np.full(n, -1, dtype=np.int64)
    if not ph.any():
        return out
    pos = np.arange(n)
    key = (df["untag_prec"].astype(str) + "|" + df["is_decoy"].astype(int).astype(str) + "|"
           + df["seq"].astype(str)).to_numpy()
    w = pd.to_numeric(df[weight_col], errors="coerce").fillna(-np.inf).to_numpy()
    tc = pd.to_numeric(df["time_channel"], errors="coerce").to_numpy()
    real = pd.DataFrame({"pos": pos[~ph], "key": key[~ph], "tc": tc[~ph], "w": w[~ph]})
    weakest = real.sort_values(["key", "w"]).drop_duplicates("key").set_index("key").pos.to_dict()
    for p in pos[ph]:
        out[p] = int(weakest.get(key[p], -1))
    return out


def rt_resid_xchannel_sd(fdc, ph):
    """tP_decoy-aware rt_resid_xchannel_sd: SD of rt_error across the REAL rows of (untag_seq, is_decoy);
    a tP_decoy row uses itself plus the real rows it sees (see ``excluded_real_row``). -1 when < 2 values."""
    err = pd.to_numeric(fdc["rt_error"], errors="coerce")
    grp = [fdc["untag_seq"], fdc["is_decoy"]]
    real_err = err.where(~ph)
    finite = real_err.notna()
    s1 = real_err.fillna(0).groupby(grp).transform("sum").to_numpy()
    s2 = (real_err.fillna(0) ** 2).groupby(grp).transform("sum").to_numpy()
    n = finite.groupby(grp).transform("sum").to_numpy().astype(float)
    sd_real = np.sqrt(np.clip((s2 - s1 ** 2 / np.maximum(n, 1)) / np.maximum(n - 1, 1), 0, None))
    out = np.where(n >= 2, sd_real, -1.0)
    if ph.any():
        ex = excluded_real_row(fdc, ph)
        e = err.to_numpy()
        for p in np.flatnonzero(ph):
            a1, a2, an = s1[p], s2[p], n[p]
            j = ex[p]
            if j >= 0 and np.isfinite(e[j]):
                a1 -= e[j]; a2 -= e[j] ** 2; an -= 1
            if np.isfinite(e[p]):
                a1 += e[p]; a2 += e[p] ** 2; an += 1
            out[p] = float(np.sqrt(max((a2 - a1 ** 2 / an) / (an - 1), 0.0))) if an >= 2 else -1.0
    return out


SIBLING_SCORE_FEATURES = ("xsib_max_pred", "xsib_n_conf", "xsib_n_channels")


def sibling_scores(fdx, ph):
    """Sibling-hit features from a first scoring pass (PredVal, Qvalue): for each row, over the precursor's
    OTHER real time channels (targets see target siblings, decoys decoy siblings) -- the best PredVal, how
    many are confident (Qvalue < 1%), and how many exist. A tP_decoy row sees every real time channel except
    the weakest one (by best PredVal), so its sibling count matches a real row's."""
    K = tP_decoy_tc() if tP_decoy_tc() is not None else int(getattr(config.args, "num_timeplex", 1))
    pv = pd.to_numeric(fdx["PredVal"], errors="coerce").to_numpy()
    cf = (pd.to_numeric(fdx["Qvalue"], errors="coerce").to_numpy() < 0.01).astype(float)
    tc = pd.to_numeric(fdx["time_channel"], errors="coerce").to_numpy()
    key = (fdx["untag_prec"].astype(str) + "|" + fdx["is_decoy"].astype(int).astype(str)).to_numpy()
    codes, gid = np.unique(key, return_inverse=True)
    G = len(codes)
    best = np.full((G, K), np.nan)
    conf = np.zeros((G, K))
    real = (~ph) & np.isfinite(tc) & (tc >= 0) & (tc < K)
    t_real = tc[real].astype(int)
    np.fmax.at(best, (gid[real], t_real), pv[real])
    np.maximum.at(conf, (gid[real], t_real), cf[real])
    have = np.isfinite(best)
    n = len(fdx)
    mx = np.zeros(n); nc = np.zeros(n); nn = np.zeros(n)
    for i in range(n):
        g = gid[i]
        cols = [k for k in range(K) if have[g, k]]
        if real[i]:
            cols = [k for k in cols if k != int(tc[i])]
        elif ph[i] and cols:
            weakest = min(cols, key=lambda k: best[g, k])
            cols = [k for k in cols if k != weakest]
        if cols:
            mx[i] = float(np.max(best[g, cols]))
            nc[i] = float(np.sum(conf[g, cols]))
            nn[i] = float(len(cols))
    return pd.DataFrame({"xsib_max_pred": mx, "xsib_n_conf": nc, "xsib_n_channels": nn}, index=fdx.index)


def report_and_drop(fdx, ph, results_folder=None):
    """Log the tP_decoy rate and drop the tP_decoy rows."""
    if not ph.any():
        return fdx
    dec = fdx["is_decoy"].to_numpy().astype(bool)
    q = pd.to_numeric(fdx["Qvalue"], errors="coerce").to_numpy()
    pv = pd.to_numeric(fdx["PredVal"], errors="coerce").to_numpy()
    real_id = (~ph) & (~dec) & (q < 0.01)
    thr = float(np.nanmin(pv[real_id])) if real_id.any() else np.inf
    in_sample = fdx["untag_prec"].isin(set(fdx.loc[real_id, "untag_prec"])).to_numpy()
    ph_t = ph & (~dec)
    ph_in = ph_t & in_sample
    above = ph_in & (pv >= thr)
    rate = float(above.sum() / max(ph_in.sum(), 1))
    rec = {"tP_decoy_time_channel": tP_decoy_tc(), "tP_decoy_target_rows": int(ph_t.sum()),
           "tP_decoy_rows_of_in_sample_precursors": int(ph_in.sum()), "tP_decoy_rows_above_1pct_cut": int(above.sum()),
           "tP_decoy_rate": rate, "real_channel_ids_1pct": int(real_id.sum())}
    logger.info(f"--tP_decoy_channel: {above.sum():,} of {ph_in.sum():,} tP_decoy rows of in-sample precursors clear "
                f"the 1% score cut (tP_decoy rate {100 * rate:.2f}%: how often a precursor present in other channels "
                f"but absent here is still called); dropping {ph.sum():,} tP_decoy rows")
    if results_folder:
        try:
            with open(os.path.join(results_folder, "tP_decoy_check.json"), "w") as fh:
                json.dump(rec, fh, indent=1)
        except Exception as e:  # pragma: no cover
            logger.warning(f"could not write tP_decoy_check.json: {e}")
    return fdx.loc[~ph].reset_index(drop=True)
