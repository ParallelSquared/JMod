"""--ms2_tol_core_k: per-peak MS2 windows = k x SD of the narrow component of a narrow Gaussian + broad
Gaussian + uniform fit to the calibrated fragment errors."""
import numpy as np
import pytest

from src.ms2_calibration import core_sd, tolerance_curve, TOL_MIN, WIDE_PPM


def _errors(rng, n, s_narrow, p_narrow=0.5, s_broad=6.0, p_broad=0.3, L=20.0):
    k = rng.choice(3, n, p=[p_narrow, p_broad, 1 - p_narrow - p_broad])
    e = np.where(k == 0, rng.normal(0, s_narrow, n), np.where(k == 1, rng.normal(0, s_broad, n), rng.uniform(-L, L, n)))
    return e[np.abs(e) <= L]


@pytest.mark.parametrize("s", [0.5, 1.0, 2.5])
def test_core_sd_recovers_the_narrow_component(s):
    rng = np.random.default_rng(1)
    a = np.abs(_errors(rng, 40000, s))
    assert core_sd(a, 20.0) == pytest.approx(s, rel=0.1)


def test_core_sd_too_few_points_is_nan():
    assert np.isnan(core_sd(np.abs(np.random.default_rng(0).normal(0, 1, 10)), 20.0))


def test_core_windows_follow_the_narrow_sd_and_k0_keeps_the_coverage_rule():
    rng = np.random.default_rng(2)
    sds = [3.0, 2.0, 1.2, 0.8, 0.5]
    parts = [_errors(rng, 20000, s, L=WIDE_PPM - 1) for s in sds]
    resid = np.concatenate(parts)
    lint = np.concatenate([np.full(len(p), 3.0 + 0.5 * i) for i, p in enumerate(parts)])
    pred = np.zeros_like(resid)
    xs, ws_core, _ = tolerance_curve(resid, lint, pred, n_bins=5, core_k=3.5)
    xs0, ws_cov, _ = tolerance_curve(resid, lint, pred, n_bins=5, core_k=0.0)
    expected = np.clip(3.5 * np.array(sds), TOL_MIN, None)
    assert np.allclose(ws_core, expected, rtol=0.15)
    assert np.all(ws_cov > ws_core)          # the coverage rule also keeps the broad component
