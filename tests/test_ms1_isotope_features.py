"""--ms1_isotope_features: MS1 isotope-envelope evidence at the row's own apex and at the sibling-implied RT
(src/timeplex_implied.py). Synthetic run: one peptide (m/z 500, 2+) eluting at 10.0 min with an averagine M+1."""
import types

import numpy as np
import pandas as pd
import pytest

import src.config as config
import src.timeplex_implied as ti

MZ, Z, APEX = 500.0, 2, 10.0
LAM = ti.AVERAGINE_M1_PER_DA * (MZ - ti.PROTON) * Z          # expected M+1 / M0
FRAGS = np.array([300.0, 400.0, 600.0])


def _scan(rt, peaks, prec_mz=None):
    mz = np.array(sorted(peaks)); inten = np.array([peaks[m] for m in mz], dtype=float)
    return types.SimpleNamespace(RT=rt, mz=mz, intens=inten, prec_mz=prec_mz)


def _spectra():
    rts = np.round(np.arange(9.4, 10.6001, 0.03), 4)
    prof = 1e6 * np.exp(-0.5 * ((rts - APEX) / 0.05) ** 2)
    ms1, ms2 = [], []
    for rt, a in zip(rts, prof):
        peaks = {}
        if a > 1:
            peaks = {MZ: a, MZ + ti.NEUTRON / Z: a * LAM, MZ + 2 * ti.NEUTRON / Z: a * 0.2}
        ms1.append(_scan(rt, peaks))
        ms2.append(_scan(rt + 0.001, {f: a / 10 for f in FRAGS} if a > 1 else {}, prec_mz=500.0))
    return types.SimpleNamespace(ms1scans=ms1, ms2scans=ms2, scan_pos={})


def _frame():
    # row 0: the peptide; row 1: a candidate whose "M0" is really the peptide's M+1; row 2: nothing there
    return pd.DataFrame({"mz": [MZ, MZ + ti.NEUTRON / Z, 700.0], "z": [Z, Z, Z], "rt": [APEX, APEX, APEX],
                         "window_mz": [500.0, 500.0, 500.0], "is_decoy": [False, False, False],
                         "coeff": [1.0, 1.0, 1.0]})


def _stores(n):
    return ti.FragStore.from_lists([FRAGS] * n), ti.FragStore.from_lists([np.array([3.0, 2.0, 1.0])] * n)


def test_own_apex_isotope_envelope():
    fdx = _frame(); fm, fi = _stores(len(fdx))
    out = ti.ms1_apex_features(fdx, _spectra(), fm, fi, ppm=10.0, isotopes=True)
    assert list(out.columns) == list(ti.MS1_APEX_FEATURES) + list(ti.APEX_ISO_FEATURES)
    a = out.iloc[0]
    assert a.xo_iso_corr > 0.99                       # M+1 and M+2 co-elute with M0
    assert a.xo_iso_r1_err < 0.05                     # M+1 / M0 is the averagine ratio
    assert a.xo_iso_any == 1
    assert a.xo_iso_m1 == -9.0                        # M0 present, nothing one neutron lighter
    b = out.iloc[1]
    assert b.xo_iso_m1 == pytest.approx(np.log2(1 / LAM), abs=1e-6)   # the lighter peak is the real M0
    assert b.xo_iso_m1 > 0
    c = out.iloc[2]
    assert [c["xo_" + k] for k in ti.ISO_SENTINELS] == list(ti.ISO_SENTINELS.values())


def test_isotopes_off_adds_no_columns_and_changes_nothing():
    fdx = _frame(); fm, fi = _stores(len(fdx))
    off = ti.ms1_apex_features(fdx, _spectra(), fm, fi, ppm=10.0)
    on = ti.ms1_apex_features(fdx, _spectra(), fm, fi, ppm=10.0, isotopes=True)
    assert list(off.columns) == list(ti.MS1_APEX_FEATURES)
    pd.testing.assert_frame_equal(off, on[list(ti.MS1_APEX_FEATURES)])


def test_implied_rt_isotope_envelope():
    # two time channels of one precursor: channel 0 is confident, so channel 1 is measured at the RT it implies
    fdx = pd.DataFrame({"mz": [MZ, MZ], "z": [Z, Z], "rt": [APEX + 0.3, APEX + 0.2], "rt_error": [0.0, 0.2],
                        "window_mz": [500.0, 500.0], "is_decoy": [False, False], "coeff": [1.0, 1.0],
                        "time_channel": [0, 1], "untag_prec": ["P_2", "P_2"], "Qvalue": [0.001, 0.5],
                        "PredVal": [0.9, 0.1]})
    fm, fi = _stores(2)
    out = ti.implied_rt_features(fdx, np.zeros(2, bool), _spectra(), fm, fi, ppm=10.0, isotopes=True)
    assert set(ti.IMPLIED_ISO_FEATURES) <= set(out.columns)
    r = out.iloc[1]                                   # implied RT = (10.2 - 0.2) + 0.0 = the true apex
    assert r.xt_imp_iso_corr > 0.99 and r.xt_imp_iso_r1_err < 0.05 and r.xt_imp_iso_any == 1
    assert out.iloc[0].xt_imp_iso_corr == ti.ISO_SENTINELS["iso_corr"]   # no confident sibling: sentinels
    plain = ti.implied_rt_features(fdx, np.zeros(2, bool), _spectra(), fm, fi, ppm=10.0)
    assert not set(ti.IMPLIED_ISO_FEATURES) & set(plain.columns)


def _resolved(monkeypatch, argv):
    ns = config.parser.parse_args(argv)
    monkeypatch.setattr(config, "args", ns)
    config.resolve_auto_defaults()
    return ns


def test_switch(monkeypatch):
    assert _resolved(monkeypatch, []).ms1_isotope_features is True
    assert _resolved(monkeypatch, ["--ms1_isotope_features"]).ms1_isotope_features is True
    a = _resolved(monkeypatch, ["--no_ms1_isotope_features"])
    assert a.ms1_isotope_features is False and a.ms1_apex_features and a.implied_rt_features
    # nothing measures them without the MS1 apex and implied-RT passes
    assert _resolved(monkeypatch, ["--no_ms1_apex_features", "--no_implied_rt_features"]).ms1_isotope_features is False
    assert _resolved(monkeypatch, ["--no_ms1_apex_features"]).ms1_isotope_features is True
