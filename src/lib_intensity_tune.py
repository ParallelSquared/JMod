"""
Library fragment-intensity tuning from the first search (``--lib_int_tune``).

The first search (``preliminary_search.fit_with_features``) annotates every PSM's
matched fragments with ion kind, ordinal, charge and observed intensity.  On the
confident PSMs (the set ``empirical_fit`` keeps for the RT fit) each matched
fragment gives r = log2(observed / library), centred within its PSM so that only
the fragment PATTERN is compared, never the PSM's overall scale.

The systematic part of r is modelled per (ion kind, fragment charge) as a smooth
function of log2 fragment MASS: binned medians, interpolated, flat beyond the
ends.  Mass rather than m/z because that is the axis library and data were
measured to disagree on (fragmentation energy / instrument differences); a
resolution artefact would act through m/z alone, and that signature was not seen.

The correction multiplies every no-loss library fragment of every entry -- targets
and decoys alike, so the target/decoy balance is untouched -- before isotope
expansion and top-N selection.  It only changes the in-memory store; no library
file or cache is written.

Before applying, the model is fitted on half of the peptides and the other half's
spectral angle (sqrt intensities, unmatched library fragments counted as 0) is
logged with the original and the tuned library intensities.
"""
import os
import re
import zlib

import numpy as np
import pandas as pd

try:
    from src.logger import logger
except Exception:  # pragma: no cover
    import logging
    logger = logging.getLogger(__name__)

from src.utils.frag_encoding import get_ion_type, get_charge, get_loss

PROTON = 1.007276
_FRAG_RE = re.compile(r"^([by])(\d+)_(\d+)$")
MAX_CORR = 2.0          # |log2| cap on any single fragment's correction
N_BINS = 10
MIN_PER_BIN = 80
MIN_FRAGS_PER_PSM = 4


def _library_frags(store, key):
    """{(kind, ordinal, charge): (mz, intensity)} for one library entry, no-loss b/y only."""
    idx = store.key_to_idx.get(key)
    if idx is None:
        return None
    out = {}
    for name, (mz, inten) in store.get_frags(idx).items():
        m = _FRAG_RE.match(name)
        if m and inten > 0:
            out[(m.group(1), int(m.group(2)), int(m.group(3)))] = (float(mz), float(inten))
    return out


def fragment_table(psms, store):
    """One row per matched no-loss b/y fragment of each confident PSM, r centred within the PSM."""
    rows, angle_inputs = [], []
    for pid, r in enumerate(psms.itertuples(index=False)):
        lib = _library_frags(store, (r.seq, float(r.z)))
        if not lib:
            continue
        obs = {}
        for k, o, c, i in zip(r.frag_kinds, r.frag_fragment_ordinals, r.frag_charges, r.frag_intensities):
            key = (str(k).lower(), int(o), int(c))
            if key in lib and i > 0:
                obs[key] = obs.get(key, 0.0) + float(i)
        if len(obs) < MIN_FRAGS_PER_PSM:
            continue
        angle_inputs.append((pid, r.seq, lib, obs))
        for key, i in obs.items():
            mz, li = lib[key]
            rows.append((pid, r.seq, key[0], min(key[2], 2), np.log2(max((mz - PROTON) * key[2], 1.0)),
                         np.log2(i) - np.log2(li)))
    T = pd.DataFrame(rows, columns=["psm", "seq", "kind", "charge", "lmass", "r"])
    T["r"] -= T.groupby("psm").r.transform("median")
    return T, angle_inputs


def fit_model(T):
    """{(kind, charge): (bin centres in log2 mass, median r)} for groups with enough data."""
    model = {}
    for (kind, ch), g in T.groupby(["kind", "charge"]):
        if len(g) < 3 * MIN_PER_BIN:
            continue
        qs = np.unique(np.quantile(g.lmass, np.linspace(0, 1, N_BINS + 1)))
        b = np.clip(np.searchsorted(qs, g.lmass.to_numpy(), side="right") - 1, 0, len(qs) - 2)
        cen, val, n = [], [], []
        for i in range(len(qs) - 1):
            s = g[b == i]
            if len(s) >= MIN_PER_BIN:
                cen.append(float(s.lmass.median())); val.append(float(s.r.median())); n.append(len(s))
        if len(cen) >= 3:
            model[(kind, int(ch))] = (np.array(cen), np.clip(np.array(val), -MAX_CORR, MAX_CORR), np.array(n))
    return model


def correction(model, kind, charge, lmass):
    """log2 correction for arrays of fragment kind ('b'/'y'), charge (int) and log2 mass."""
    out = np.zeros(len(lmass))
    ch = np.minimum(np.asarray(charge), 2)
    for (k, c), (x, y, _) in model.items():
        m = (np.asarray(kind) == k) & (ch == c)
        if m.any():
            out[m] = np.interp(np.asarray(lmass)[m], x, y)
    return out


def _angle(lib, obs, model):
    keys = list(lib)
    li = np.array([lib[k][1] for k in keys])
    if model is not None:
        lm = np.log2(np.maximum([(lib[k][0] - PROTON) * k[2] for k in keys], 1.0))
        li = li * 2.0 ** correction(model, [k[0] for k in keys], [k[2] for k in keys], lm)
    ob = np.array([obs.get(k, 0.0) for k in keys])
    a, b = np.sqrt(ob), np.sqrt(li)
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else np.nan


def heldout_check(T, angle_inputs):
    """Fit on one half of the peptides, score the other half (both directions)."""
    fold = T.seq.map(lambda s: zlib.crc32(str(s).encode()) % 2)
    before, after = [], []
    for f in (0, 1):
        m = fit_model(T[fold != f])
        for pid, seq, lib, obs in angle_inputs:
            if zlib.crc32(str(seq).encode()) % 2 == f:
                before.append(_angle(lib, obs, None)); after.append(_angle(lib, obs, m))
    b, a = np.array(before), np.array(after)
    ok = np.isfinite(b) & np.isfinite(a)
    return np.median(b[ok]), np.median(a[ok]), float(np.mean(a[ok] > b[ok])), int(ok.sum())


def apply_model(store, model):
    """Scale every no-loss b/y fragment intensity in place (spectrum arrays and frag dict data)."""
    def scale(codes, mz, inten):
        kind = np.where(get_ion_type(codes) == 0, "b", np.where(get_ion_type(codes) == 1, "y", ""))
        ch = get_charge(codes)
        ok = (kind != "") & (get_loss(codes) == 0) & (inten > 0)
        if not ok.any():
            return 0
        lm = np.log2(np.maximum((mz[ok] - PROTON) * ch[ok], 1.0))
        inten[ok] = inten[ok] * 2.0 ** correction(model, kind[ok], ch[ok], lm)
        return int(ok.sum())
    n1 = scale(np.asarray(store.frag_names_data), np.asarray(store.spectrum_mz), store.spectrum_int)
    n2 = 0
    if store.frag_data is not None and len(store.frag_data):
        col = np.ascontiguousarray(store.frag_data[:, 1])
        n2 = scale(np.asarray(store.frag_keys_data), np.asarray(store.frag_data[:, 0]), col)
        store.frag_data[:, 1] = col
    return n1, n2


def tune_library_intensities(store, psms, results_folder=None):
    T, angle_inputs = fragment_table(psms, store)
    if len(T) < 1000:
        logger.warning(f"--lib_int_tune: only {len(T)} matched fragments on confident first-search PSMs; "
                       f"library left unchanged")
        return None
    b, a, frac_better, n = heldout_check(T, angle_inputs)
    model = fit_model(T)
    logger.info(f"--lib_int_tune: {len(T):,} matched fragments from {T.psm.nunique():,} confident first-search PSMs; "
                f"held-out spectral angle (sqrt) median {b:.4f} -> {a:.4f}, better for {100 * frac_better:.1f}% "
                f"of {n:,} PSMs")
    rows = []
    for (k, c), (x, y, nn) in sorted(model.items()):
        logger.info(f"   {k}{c}+: log2 correction from {y[0]:+.2f} at {2 ** x[0]:.0f} Da to {y[-1]:+.2f} "
                    f"at {2 ** x[-1]:.0f} Da ({int(nn.sum()):,} fragments)")
        rows.extend((k, c, 2 ** xi, yi, ni) for xi, yi, ni in zip(x, y, nn))
    if results_folder is not None:
        pd.DataFrame(rows, columns=["kind", "charge", "mass_Da", "log2_correction", "n"]).to_csv(
            os.path.join(results_folder, "first_search", "lib_int_tune_model.csv"), index=False)
    n1, n2 = apply_model(store, model)
    logger.info(f"--lib_int_tune: rescaled {n1:,} spectrum peaks and {n2:,} fragment entries "
                f"(targets and decoys)")
    return model
