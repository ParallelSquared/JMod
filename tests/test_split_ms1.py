"""Split-MS1 merging in load_files: each cycle's MS1 scans over different m/z
ranges are read as one full-range MS1 scan."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils.io import load_files
from src.utils.io.load_files import (
    PEAK_INT_DTYPE,
    PEAK_MZ_DTYPE,
    Spectrum,
    SpectrumFile,
    _merged_ms1_scans,
)

LOW, HIGH = (480.0, 665.0), (665.0, 920.0)


def _ms1(scan_num, rt, window, mz, intens=None, tic=None):
    spec = Spectrum()
    spec.id = f"scan={scan_num}"
    spec.scan_num = scan_num
    spec.level = 1
    spec.RT = rt
    spec.scanwindow = list(window)
    spec.mz = np.asarray(mz, dtype=PEAK_MZ_DTYPE)
    spec.intens = np.asarray(intens if intens is not None else np.ones(len(mz)), dtype=PEAK_INT_DTYPE)
    spec.TIC = float(spec.intens.sum()) if tic is None else tic
    return spec


@pytest.fixture
def warnings(monkeypatch):
    seen = []
    monkeypatch.setattr(load_files.logger, "warning", lambda msg, *a, **k: seen.append(msg))
    return seen


def test_single_window_is_left_alone():
    scans = [_ms1(i, i * 0.1, (400.0, 1200.0), [500.0, 390.0]) for i in range(1, 5)]
    out, n = _merged_ms1_scans(scans)
    assert n == 0
    assert out is scans
    # no trimming either: the peak outside the recorded window survives
    assert len(out[0].mz) == 2


def test_alternating_windows_merge_one_scan_per_cycle():
    scans = [
        _ms1(1, 1.00, LOW, [500.0, 600.0], [10, 20]),
        _ms1(2, 1.01, HIGH, [700.0, 800.0], [30, 40]),
        _ms1(3, 1.02, LOW, [510.0], [50]),
        _ms1(4, 1.03, HIGH, [710.0], [60]),
    ]
    out, n = _merged_ms1_scans(scans)
    assert n == 2 and len(out) == 2
    first = out[0]
    np.testing.assert_allclose(first.mz, [500, 600, 700, 800])
    np.testing.assert_allclose(first.intens, [10, 20, 30, 40])
    assert first.mz.dtype == PEAK_MZ_DTYPE and first.intens.dtype == PEAK_INT_DTYPE
    # the merged scan is the cycle's first scan: its number, id and RT
    assert (first.scan_num, first.id, first.RT) == (1, "scan=1", 1.00)
    assert first.scanwindow == [480.0, 920.0]
    assert first.TIC == pytest.approx(100.0)
    assert out[1].scan_num == 3


def test_each_scan_contributes_only_its_own_window():
    # peaks outside a scan's window (imperfect transmission) are dropped
    low = _ms1(1, 1.0, LOW, [470.0, 500.0, 700.0])
    high = _ms1(2, 1.01, HIGH, [600.0, 800.0, 930.0])
    out, _ = _merged_ms1_scans([low, high])
    np.testing.assert_allclose(out[0].mz, [500, 800])


def test_peak_on_a_shared_boundary_is_taken_once():
    low = _ms1(1, 1.0, LOW, [665.0], [5])
    high = _ms1(2, 1.01, HIGH, [665.0, 920.0], [7, 9])
    out, _ = _merged_ms1_scans([low, high])
    # [480, 665) from the low scan, [665, 920] from the high one
    np.testing.assert_allclose(out[0].mz, [665, 920])
    np.testing.assert_allclose(out[0].intens, [7, 9])


def test_window_order_in_a_cycle_does_not_matter():
    out, n = _merged_ms1_scans([_ms1(1, 1.0, HIGH, [700.0]), _ms1(2, 1.01, LOW, [500.0]),
                              _ms1(3, 1.02, HIGH, [710.0]), _ms1(4, 1.03, LOW, [510.0])])
    assert n == 2
    np.testing.assert_allclose(out[0].mz, [500, 700])
    assert out[0].scan_num == 1


def test_incomplete_cycle_is_kept_and_trimmed():
    scans = [_ms1(1, 1.0, LOW, [500.0]), _ms1(2, 1.01, HIGH, [700.0]),
             _ms1(3, 1.02, LOW, [510.0, 700.0])]
    out, n = _merged_ms1_scans(scans)
    assert n == 1 and len(out) == 2
    assert out[1].scan_num == 3
    np.testing.assert_allclose(out[1].mz, [510])


def test_overlapping_windows_warn_and_split_at_the_middle(warnings):
    a, b = (400.0, 700.0), (650.0, 1000.0)
    out, n = _merged_ms1_scans([_ms1(1, 1.0, a, [600.0, 670.0, 690.0]),
                              _ms1(2, 1.01, b, [660.0, 680.0, 800.0])])
    assert n == 1
    assert any("overlap" in w for w in warnings)
    # cut at 675: 600, 670 from the first scan, 680, 800 from the second
    np.testing.assert_allclose(out[0].mz, [600, 670, 680, 800])


def test_nested_windows_are_not_merged(warnings):
    scans = [_ms1(1, 1.0, (400.0, 1200.0), [500.0]), _ms1(2, 1.01, (500.0, 600.0), [550.0])]
    out, n = _merged_ms1_scans(scans)
    assert n == 0 and out is scans
    assert any("inside" in w for w in warnings)


def test_spectrum_file_bookkeeping_follows_the_merge():
    sf = SpectrumFile()
    sf.ms1scans = [_ms1(1, 1.00, LOW, [500.0]), _ms1(3, 1.02, HIGH, [700.0]),
                   _ms1(5, 1.04, LOW, [510.0]), _ms1(7, 1.06, HIGH, [710.0])]
    ms2 = Spectrum()
    ms2.scan_num, ms2.RT, ms2.level = 4, 1.03, 2
    sf.ms2scans = [ms2]
    sf.ms1_by_id = {s.scan_num: i for i, s in enumerate(sf.ms1scans)}
    sf.ms2_by_id = {4: 0}
    sf.scan_pos = {1: [1, 0], 3: [1, 1], 5: [1, 2], 7: [1, 3], 4: [2, 0]}

    sf.merge_split_ms1()
    sf.build_ms2_to_ms1_map()

    assert [s.scan_num for s in sf.ms1scans] == [1, 5]
    assert sf.ms1_by_id == {1: 0, 5: 1}
    assert sf.scan_pos == {1: [1, 0], 5: [1, 1], 4: [2, 0]}
    assert sf.get_by_idx(5) is sf.ms1scans[1]
    # the MS2 at RT 1.03 now pairs with the merged scan at 1.04, which covers it
    assert sf.ms2_to_ms1_scan_num[0] == 5
