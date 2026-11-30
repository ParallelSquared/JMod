"""--feature_rt_windows: the time windows of the MS1 apex / isotope and implied-RT features follow each run's own
peak width, scan spacing and implied-RT precision (src/timeplex_implied.py) instead of fixed minutes. The peak
width is the first search's value per time channel; it is measured on the candidate rows only without one."""
import inspect
import types

import numpy as np
import pandas as pd
import pytest

import src.config as config
import src.timeplex_implied as ti

FRAGS = np.array([300.0, 400.0, 600.0])
MZ = 500.0


def _scan(rt, peaks, prec_mz=None):
    mz = np.array(sorted(peaks)); inten = np.array([peaks[m] for m in mz], dtype=float)
    return types.SimpleNamespace(RT=rt, mz=mz, intens=inten, prec_mz=prec_mz)


def _spectra(peaks, step=0.005, t0=9.0, t1=21.0):
    """One isolation window. ``peaks``: (apex RT, Gaussian sigma) of the one precursor (m/z 500) and its fragments."""
    rts = np.round(np.arange(t0, t1, step), 5)
    a = sum(1e6 * np.exp(-0.5 * ((rts - c) / s) ** 2) for c, s in peaks)
    ms1 = [_scan(rt, {MZ: v} if v > 1 else {}) for rt, v in zip(rts, a)]
    ms2 = [_scan(rt + 0.0005, {f: v / 10 for f in FRAGS} if v > 1 else {}, prec_mz=500.0) for rt, v in zip(rts, a)]
    return types.SimpleNamespace(ms1scans=ms1, ms2scans=ms2, scan_pos={})


def _frame(rts, tcs):
    n = len(rts)
    return pd.DataFrame({"mz": [MZ] * n, "z": [2] * n, "rt": rts, "window_mz": [500.0] * n, "is_decoy": [False] * n,
                         "coeff": [1.0] * n, "time_channel": tcs})


def _stores(n):
    return ti.FragStore.from_lists([FRAGS] * n), ti.FragStore.from_lists([np.array([3.0, 2.0, 1.0])] * n)


def test_time_windows_give_the_fixed_values_at_a_tenth_of_a_minute():
    assert ti.time_windows(0.1, 0.03, 0.06) == pytest.approx(ti.FIXED_WINDOWS)
    assert ti.time_windows(0.1, 0.03) == pytest.approx(ti.FIXED_WINDOWS)


def test_time_windows_scale_with_the_peak_width():
    assert ti.time_windows(0.03, 0.005) == pytest.approx((0.018, 0.045, 0.09, 0.045))
    wide, narrow = ti.time_windows(0.2, 0.005), ti.time_windows(0.05, 0.005)
    assert np.allclose(np.array(wide) / np.array(narrow), 4.0)


def test_time_windows_never_hold_too_few_scans():
    # peaks narrower than the scan spacing: every window is set by the scan interval instead
    wc, wf0, wf1, wp = ti.time_windows(0.01, 0.02)
    assert wc == pytest.approx(0.02) and wf0 == pytest.approx(0.04) and wf1 == pytest.approx(0.10)
    assert wp == pytest.approx(0.04)
    assert wf1 - wf0 >= 3 * 0.02 - 1e-12              # three scans in each flank


def test_centre_covers_the_spread_of_the_implied_rt():
    wc, wf0, wf1, wp = ti.time_windows(0.05, 0.005, sigma=0.08)
    assert wc == pytest.approx(0.08)                  # wider than 0.6 FWHM = 0.03
    assert wf0 > wc and wp > wc
    assert ti.time_windows(0.05, 0.005, sigma=0.01)[0] == pytest.approx(0.03)
    assert ti.time_windows(0.05, 0.005, sigma=np.nan) == ti.time_windows(0.05, 0.005)


def test_half_max_width_of_a_sampled_gaussian():
    t = np.arange(-1, 1, 0.01)
    for s in (0.03, 0.1):
        y = np.exp(-0.5 * (t / s) ** 2)
        assert ti._half_max_width(t, y, int(np.argmax(y))) == pytest.approx(2.3548 * s, rel=0.02)
    assert np.isnan(ti._half_max_width(t, np.ones_like(t), 50))        # no half-maximum crossing
    assert np.isnan(ti._half_max_width(t, np.zeros_like(t), 50))       # no signal


def _two_channel_context(mode="auto", ph=None, drt=None, n=60, **kw):
    # time channel 0 elutes at 10 min with sigma 0.02 (FWHM 0.047), time channel 1 at 20 min with sigma 0.05 (0.118)
    sp = _spectra([(10.0, 0.02), (20.0, 0.05)])
    fdx = _frame([10.0] * n + [20.0] * n, [0] * n + [1] * n)
    fm, fi = _stores(len(fdx))
    return fdx, ti._context(fdx, sp, fm, fi, 10.0, np.arange(len(fdx)), windows=mode, ph=ph, drt=drt, **kw)


def test_first_search_widths_are_indexed_by_time_channel():
    assert ti._first_search_widths([0.03, 0.04, 0.05], [0.0, 1.0, 2.0]) == pytest.approx([0.03, 0.04, 0.05, 0.04])
    assert ti._first_search_widths([0.03, 0.04, 0.05], [0.0, 2.0]) == pytest.approx([0.03, 0.05, 0.04])
    assert ti._first_search_widths([0.07], [0.0, 1.0]) == pytest.approx([0.07, 0.07, 0.07])       # one value for the run
    assert ti._first_search_widths(0.07, [0.0]) == pytest.approx([0.07, 0.07])
    # a channel without a usable value, or beyond the list, takes the run-wide one
    assert ti._first_search_widths([0.03, np.nan, 0.05], [0.0, 1.0, 2.0]) == pytest.approx([0.03, 0.04, 0.05, 0.04])
    assert ti._first_search_widths([0.03, 0.05], [0.0, 1.0, 2.0]) == pytest.approx([0.03, 0.05, 0.04, 0.04])
    for nothing in (None, [], [np.nan], [0.0, -1.0]):
        assert ti._first_search_widths(nothing, [0.0, 1.0]) is None


def test_windows_take_the_first_search_peak_width_not_the_rows():
    # the rows' own fragment traces are 0.047 and 0.118 min wide; the first search says 0.2 and 0.3 min
    fdx, g = _two_channel_context(peak_fwhm=[0.2, 0.3])
    info = g["win_info"]
    assert info["source"] == "first search" and info["fwhm"] == pytest.approx([0.2, 0.3, 0.25])
    assert info["n"] is None and info["rows_fwhm"] is None                # nothing was measured on the rows
    assert g["W2"][0] == pytest.approx(ti.time_windows(0.2, 0.005))
    assert g["W2"][1] == pytest.approx(ti.time_windows(0.3, 0.005))
    assert g["W2"][2] == pytest.approx(ti.time_windows(0.25, 0.005))      # run-wide
    assert g["W1"][0] == pytest.approx(ti.time_windows(0.2, 0.005))


def test_wrong_calibration_rows_do_not_narrow_the_windows():
    # the failure this replaces: calibration rows that are not real peaks (here one-scan spikes) read a width of
    # under two scans, and the windows followed it
    rts = np.round(np.arange(9.0, 11.0, 0.005), 5)
    spike = lambda rt: {f: 1e5 for f in FRAGS} if abs(rt - 10.0) < 1e-6 else {}
    sp = types.SimpleNamespace(ms1scans=[_scan(rt, {}) for rt in rts],
                               ms2scans=[_scan(rt, spike(rt), prec_mz=500.0) for rt in rts], scan_pos={})
    fdx = _frame([10.0] * 60, [0] * 60)
    fm, fi = _stores(len(fdx))
    rows = ti._context(fdx, sp, fm, fi, 10.0, np.arange(60))
    assert rows["win_info"]["source"] == "rows" and rows["win_info"]["fwhm"][0] < 2 * 0.005
    first = ti._context(fdx, sp, fm, fi, 10.0, np.arange(60), peak_fwhm=[0.03])
    assert first["win_info"]["fwhm"] == pytest.approx([0.03, 0.03])
    assert first["W2"][0] == pytest.approx((0.018, 0.045, 0.09, 0.045))


def test_crosscheck_reports_the_rows_beside_the_first_search(monkeypatch):
    said = []
    monkeypatch.setattr(ti.logger, "info", lambda m, *a, **k: said.append(str(m)))
    _, g = _two_channel_context(peak_fwhm=[0.05, 0.12], crosscheck=True)
    info = g["win_info"]
    assert info["source"] == "first search" and info["fwhm"] == pytest.approx([0.05, 0.12, 0.085])
    assert info["rows_fwhm"][0] == pytest.approx(2.3548 * 0.02, rel=0.03)
    assert info["rows_fwhm"][1] == pytest.approx(2.3548 * 0.05, rel=0.03)
    assert g["W2"][0] == pytest.approx(ti.time_windows(0.05, 0.005))      # the cross-check changes nothing
    ti._log_windows("x", g)
    assert "(first search)" in said[-1] and "calibration rows read" in said[-1]


def test_tp_decoy_rows_use_the_run_wide_first_search_width():
    ph = np.zeros(120, bool); ph[60:] = True
    _, g = _two_channel_context(ph=ph, peak_fwhm=[0.04, 0.06, 0.08])
    assert g["win_info"]["levels"] == [0.0]
    assert g["W2"][0] == pytest.approx(ti.time_windows(0.04, 0.005))
    assert set(g["row_grp"][60:]) == {1} and g["W2"][1] == pytest.approx(ti.time_windows(0.06, 0.005))


def test_without_a_first_search_width_the_rows_are_measured_with_a_warning(monkeypatch):
    warned = []
    monkeypatch.setattr(ti.logger, "warning", lambda m, *a, **k: warned.append(str(m)))
    for nothing in (None, [np.nan, np.nan]):
        warned.clear()
        _, g = _two_channel_context(peak_fwhm=nothing)
        assert g["win_info"]["source"] == "rows" and g["win_info"]["n"] == [60, 60]
        assert len(warned) == 1 and "no peak width from the first search" in warned[0]


def test_the_first_search_width_reaches_the_features():
    import src.fdr_analysis as fdr_analysis
    import src.rt_alignment as rt_alignment
    import src.run_jmod as run_jmod
    from src.models.run_state import RunState
    assert "peak_fwhm_by_channel" in RunState.__slots__
    assert "runState.peak_fwhm_by_channel = None" in inspect.getsource(run_jmod.first_search)
    assert "peak_fwhm=runState.peak_fwhm_by_channel" in inspect.getsource(run_jmod.score_and_report)
    for fit in (rt_alignment.MZRTfit, rt_alignment.MZRTfit_timeplex):
        assert "runState.peak_fwhm_by_channel = [" in inspect.getsource(fit)
    assert "peak_fwhm" in inspect.signature(fdr_analysis.process_data).parameters
    assert inspect.getsource(fdr_analysis.process_data).count("peak_fwhm=peak_fwhm") == 2
    for f in (ti.ms1_apex_features, ti.implied_rt_features):
        assert inspect.signature(f).parameters["peak_fwhm"].default is None


def test_each_time_channel_gets_windows_from_its_own_peak_width():
    # the fallback: no first-search width, so the rows' own fragment traces are measured
    fdx, g = _two_channel_context()
    info = g["win_info"]
    assert info["source"] == "rows"
    assert info["levels"] == [0.0, 1.0] and info["n"] == [60, 60]
    assert info["fwhm"][0] == pytest.approx(2.3548 * 0.02, rel=0.03)
    assert info["fwhm"][1] == pytest.approx(2.3548 * 0.05, rel=0.03)
    assert info["dt2"] == pytest.approx(0.005, abs=1e-6) and info["dt1"] == pytest.approx(0.005, abs=1e-6)
    assert g["W2"][0] == pytest.approx(ti.time_windows(info["fwhm"][0], 0.005))
    assert g["W2"][1] == pytest.approx(ti.time_windows(info["fwhm"][1], 0.005))
    assert g["W2"].shape == (3, 4)                    # two time channels + the run-wide row
    assert list(g["row_grp"][:60]) == [0] * 60 and list(g["row_grp"][60:]) == [1] * 60
    assert g["W2"][1, 0] / g["W2"][0, 0] == pytest.approx(2.5, rel=0.05)


def test_tp_decoy_rows_use_the_run_wide_windows_and_do_not_calibrate():
    ph = np.zeros(120, bool); ph[60:] = True          # call time channel 1 the tP_decoy channel
    fdx, g = _two_channel_context(ph=ph)
    assert g["win_info"]["levels"] == [0.0]           # the only real channel
    assert set(g["row_grp"][60:]) == {1}              # index 1 = run-wide here
    assert g["W2"][1] == pytest.approx(g["W2"][0])    # run-wide = the real channel's, not the wide tP_decoy peaks


def test_fixed_mode_and_the_fallback_keep_the_fixed_windows():
    _, g = _two_channel_context(mode="fixed")
    assert g["win_info"] is None and np.allclose(g["W2"], ti.FIXED_WINDOWS) and np.allclose(g["W1"], ti.FIXED_WINDOWS)
    _, g = _two_channel_context(n=10)                 # too few calibration peaks to measure a width
    assert g["win_info"] is None and np.allclose(g["W2"], ti.FIXED_WINDOWS)


def test_spread_of_own_minus_sibling_rt_error_widens_the_centre():
    rng = np.random.default_rng(0)
    drt = np.concatenate([rng.normal(0, 0.10, 60), np.full(60, np.nan)])     # measured in time channel 0 only
    _, g = _two_channel_context(drt=drt)
    s0 = g["win_info"]["sigma"][0]
    assert s0 == pytest.approx(0.10, rel=0.35)
    assert g["W2"][0, 0] == pytest.approx(s0)         # wider than 0.6 x 0.047
    assert g["win_info"]["sigma"][1] == pytest.approx(s0)   # no pairs in channel 1: the run-wide value


def test_a_neighbouring_peak_is_not_counted_with_run_sized_windows():
    # narrow peaks (FWHM 0.024 min). The row's centre is 0.05 min from a peak that is not its own: the fixed
    # +-0.06 min centre reaches it and reports a peak; the run-sized centre (+-0.014 min) does not, and the
    # neighbour falls in the flanks instead, so the prominence says "next door, not here".
    sp = _spectra([(10.0, 0.01), (12.05, 0.01)])
    fdx = _frame([10.0] * 60 + [12.0], [0] * 61)
    fm, fi = _stores(len(fdx))
    got = {}
    for mode in ("fixed", "auto"):
        ti._G.clear(); ti._G.update(ti._context(fdx, sp, fm, fi, 10.0, np.arange(60), windows=mode))
        got[mode] = ti._measure(60, 12.0)
        own = ti._measure(0, 10.0)
        assert own["xt_imp_ms1_prom"] > 10 and own["xt_imp_prom"] > 5          # a real peak is found either way
    ti._G.clear()
    assert got["fixed"]["xt_imp_ms1_prom"] > 10 and got["fixed"]["xt_imp_prom"] > 5
    assert got["auto"]["xt_imp_ms1_prom"] < 0 and got["auto"]["xt_imp_prom"] < 0


def test_features_run_end_to_end_with_run_sized_windows(monkeypatch):
    said = []
    monkeypatch.setattr(ti.logger, "info", lambda m, *a, **k: said.append(str(m)))
    sp = _spectra([(10.0, 0.02)])
    fdx = _frame([10.0] * 60, [0] * 60)
    fm, fi = _stores(len(fdx))
    out = ti.ms1_apex_features(fdx, sp, fm, fi, ppm=10.0, isotopes=True, peak_fwhm=[0.047])
    # (the fragment trace is a square-root projection, so its correlation with the MS1 trace is just under 1)
    assert (out.xo_ms1_prom > 10).all() and (out.xo_ms1_corr > 0.95).all()
    assert any("time windows set from this run" in m and "[0.047, 0.047] min (first search)" in m for m in said)
    said.clear()
    rows = ti.ms1_apex_features(fdx, sp, fm, fi, ppm=10.0, isotopes=True)                    # no first-search width
    assert (rows.xo_ms1_prom > 10).all()
    assert any("from the fragment traces of [60] calibration rows" in m for m in said)
    said.clear()
    fixed = ti.ms1_apex_features(fdx, sp, fm, fi, ppm=10.0, isotopes=True, windows="fixed")
    assert (fixed.xo_ms1_prom > 10).all()
    assert any("fixed time windows" in m for m in said)


def _resolved(monkeypatch, argv):
    ns = config.parser.parse_args(argv)
    monkeypatch.setattr(config, "args", ns)
    config.resolve_auto_defaults()
    return ns


def test_switch(monkeypatch):
    assert _resolved(monkeypatch, []).feature_rt_windows == "auto"
    assert _resolved(monkeypatch, ["--feature_rt_windows", "fixed"]).feature_rt_windows == "fixed"
