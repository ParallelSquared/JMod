#  Copyright (c) 2026 Parallel Squared Technology Institute
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

import os
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from src import config
from src import ms2_set_fit as m
from src.utils.frag_encoding import encode_frag_names


def test_build_rows_merges_fragments_within_tolerance():
    # 500 and 500.004 are 8 ppm apart: one row at 10 ppm; 600 its own
    mz = np.array([600.0, 500.0, 500.004])
    row, M, lo, hi, centre = m.build_rows(mz, [0, 0, 1], [1.0, 2.0, 3.0], 2, 10e-6)
    assert row.tolist() == [1, 0, 0]
    assert M.tolist() == [[2.0, 3.0], [1.0, 0.0]]
    assert np.all(np.diff(lo) > 0) and np.all(np.diff(hi) > 0)
    assert centre[0] == pytest.approx(500.002)


def test_build_rows_sums_one_columns_fragments_in_a_row():
    _, M, *_ = m.build_rows(np.array([500.0, 500.001]), [0, 0], [1.0, 2.0], 1, 10e-6)
    assert M.tolist() == [[3.0]]


def test_assign_peaks_inside_outside_and_overlap():
    lo, hi = np.array([99.0, 100.5]), np.array([101.0, 102.0])
    rows = m.assign_peaks([98.0, 100.0, 100.7, 101.5, 103.0], lo, hi)
    # 100.7 is in both ranges: the first row takes it
    assert rows.tolist() == [-1, 0, 0, 1, -1]
    assert m.assign_peaks([1.0], np.zeros(0), np.zeros(0)).tolist() == [-1]


def test_fits_recover_the_coefficients():
    M = np.array([[1.0, 1.0], [0.5, 0.5], [1.0, 0.0], [0.0, 1.0]])
    y = M @ np.array([3.0, 0.0])
    assert m.fit_nnls(M, y) == pytest.approx([3.0, 0.0], abs=1e-6)
    coeff, weights = m.fit_huber(M, y)
    assert coeff == pytest.approx([3.0, 0.0], rel=1e-2, abs=1e-2)
    assert weights.shape == (4,)


def test_fits_of_nothing_are_zero():
    M = np.ones((3, 2))
    assert m.fit_nnls(M, np.zeros(3)).tolist() == [0.0, 0.0]
    assert m.fit_huber(M, np.zeros(3))[0].tolist() == [0.0, 0.0]


def _ms2(scan_num, rt, lo, hi, mz=(), intens=()):
    return SimpleNamespace(scan_num=scan_num, RT=rt, ms1window=np.array([lo, hi]), im_lo=None, im_hi=None,
                           mz=np.asarray(mz, dtype=float), intens=np.asarray(intens, dtype=float), mobility=None)


def test_scan_layout_cycles_and_windows():
    scans = [_ms2(n, n * 0.1, lo, lo + 2) for n, lo in [(2, 499), (3, 501), (5, 499), (6, 501)]]
    layout = m.ScanLayout(scans)
    assert layout.lo.tolist() == [499, 501]
    assert [s.tolist() for s in layout.scans] == [[0, 2], [1, 3]]
    assert layout.by_scan_num == {2: (0, 0), 3: (1, 0), 5: (0, 1), 6: (1, 1)}
    windows, first = layout.windows_holding([500.0, 502.5, 600.0])
    assert windows.tolist() == [0, 1] and first.tolist() == [0, 1, -1]
    assert layout.nearest_cycle(0, 0.45) == 1


# ---------------------------------------------------------------------------
# One plex set, end to end: channel 0 present, channel 4 absent, 8 the decoy
# channel.  2 Th windows, the channels 2 Th apart, so they sit in different
# windows; only the combined scan has them together.
# ---------------------------------------------------------------------------

_TAG = "PSMtag_5plex"
_SHARED = [(300.0, 1.0), (400.0, 0.5)]            # every channel's
_SPECIFIC = {"0": 700.0, "4": 702.0, "8": 704.0}   # one fragment each, moves with the channel
_PREC = {"0": 500.0, "4": 502.0, "8": 504.0}


def _seq(c):
    return f"({_TAG}-{c})AAAAK({_TAG}-{c})"


class _Library:
    def __init__(self):
        self.keys = [(_seq(c), 2.0) for c in _PREC]
        self.key_to_idx = {k: i for i, k in enumerate(self.keys)}
        self.prec_mz = np.array(list(_PREC.values()))
        self.codes = encode_frag_names(["y1_1", "y2_1", "b3_1"])

    def get_spectrum(self, idx):
        c = list(_PREC)[idx]
        return np.array(_SHARED + [(_SPECIFIC[c], 1.0)])

    def get_ordered_frag_codes(self, idx):
        return self.codes


def _run(n_cycles=11, apex=5, amount=1000.0, empty_cycles=()):
    """A run of n_cycles cycles: an MS1 scan, then windows 499-501 .. 505-507
    and a far one, 599-601.  Channel 0's fragments are in its window (499-501),
    Gaussian over the cycles about *apex*, with a peak that matches nothing
    (alone in *empty_cycles*)."""
    ms1, ms2, n = [], [], 0
    for c in range(n_cycles):
        ms1.append(SimpleNamespace(scan_num=n, RT=float(c)))
        n += 1
        a = amount * np.exp(-0.5 * ((c - apex) / 1.5) ** 2)
        for lo in (499, 501, 503, 505, 599):
            if lo == 499 and c in empty_cycles:
                mz, it = [350.0], [77.0]
            elif lo == 499:
                mz, it = [300.0, 350.0, 400.0, 700.0], [a, 77.0, 0.5 * a, a]
            else:
                mz, it = [], []
            ms2.append(_ms2(n, c + 0.01 * lo / 100, lo, lo + 2, mz, it))
            n += 1
    return SimpleNamespace(ms1scans=ms1, ms2scans=ms2)


def _ids(spectra, apex=5):
    ms1_scans = [s.scan_num for s in spectra.ms1scans]
    trace = np.array(ms1_scans[apex - 3:apex + 4])
    rows = []
    for c in _PREC:
        rows.append(dict(seq=_seq(c), z=2.0, mz=_PREC[c], coeff=10.0 if c == "0" else 1.0, rt=float(apex),
                         Ms1_spec_id=ms1_scans[apex], is_decoy=False, is_decoy_channel=c == "8",
                         channel=int(c), PlexSet_Qvalue=0.001, untag_prec="AAAAK_2", untag_seq="AAAAK",
                         file_name="f", protein="P1",
                         plexfittrace_spec_all=None if c == "8" else trace))
    # another set, an interferer in the main search
    rows.append(dict(seq=f"({_TAG}-0)CCCCK({_TAG}-0)", z=2.0, mz=600.0, coeff=5.0, rt=float(apex),
                     Ms1_spec_id=ms1_scans[apex], is_decoy=False, is_decoy_channel=False, channel=0,
                     PlexSet_Qvalue=0.5, untag_prec="CCCCK_2", untag_seq="CCCCK", file_name="f", protein="P2",
                     plexfittrace_spec_all=None))
    return pd.DataFrame(rows)


@pytest.fixture
def tag(monkeypatch):
    from src.mass_tags import available_tags
    monkeypatch.setattr(config.args, "ppm", 10.0, raising=False)
    monkeypatch.setattr(config.args, "timeplex", False, raising=False)
    return available_tags[_TAG].select_channels(["0", "4"]).with_decoy_channel()


def _context(spectra, tag, ids, scan_coeffs=None):
    ctx = m._Context()
    ctx.mass_tag, ctx.silac, ctx.library = tag, None, _Library()
    ctx.ms2scans, ctx.layout = spectra.ms2scans, m.ScanLayout(spectra.ms2scans)
    ctx.ms1_rt = {s.scan_num: s.RT for s in spectra.ms1scans}
    ctx.tol, ctx.im_tol, ctx.qvalue_column = 10e-6, 0.0, "PlexSet_Qvalue"
    ctx.scan_coeffs, ctx.untag_code, ctx.untag_names = m._scan_coeff_arrays(scan_coeffs, ids)
    return ctx


def test_fit_set_gives_the_present_channel_and_not_the_others(tag):
    spectra = _run()
    ids = _ids(spectra)
    tables, used = m.fit_set(0, ids[ids["untag_prec"] == "AAAAK_2"], _context(spectra, tag, ids))

    s = tables["sets"].row(0, named=True)
    assert s["apex_cycle"] == 5 and s["apex_source"] == "ms1_voted"
    assert s["cycles"] == [2, 3, 4, 5, 6, 7, 8]
    # every channel's >= 1% isotopes, and nothing in the far window
    assert s["window_lo"] == [499.0, 501.0, 503.0, 505.0]
    assert len(used) == 4 * 7

    channels = tables["channels"]
    assert channels["channel"].to_list() == ["0", "4", "8"]
    assert channels["is_decoy_channel"].to_list() == [False, False, True]

    coeffs = tables["coeffs"].filter(pl.col("cycle") == 5).sort("col")
    assert coeffs["coeff_nnls"].to_list() == pytest.approx([1000.0, 0.0, 0.0], abs=1e-6)
    # The main search's fit is not an exact NNLS: its elastic net shares some of
    # channel 0 with near-identical columns, and on this 5-row toy the Tukey
    # pass drops channel 0's own channel-specific row.  Most of it, not all
    huber = coeffs["coeff_huber"].to_list()
    assert huber[0] > 900.0 and max(huber[1:]) < 0.05 * huber[0]

    # shared fragments are one row each, channel-specific ones their own:
    # 2 + 3 rows, the same in every cycle
    assert tables["rows"].height == 5
    assert tables["observed"].height == 5 * 7
    # 350 matched nothing: kept out of the fit and out of the matches
    stats = tables["fit_stats"].filter(pl.col("cycle") == 5).row(0, named=True)
    assert stats["n_peaks"] == 4 and stats["n_peaks_matched"] == 3
    assert stats["nnls_pearson"] == pytest.approx(1.0)
    assert 350.0 not in tables["rows"]["row_mz"].to_list()
    # the library as searched, every channel's fragments, each with its row
    assert tables["library"].height == 3 * 3
    assert tables["library"].filter(pl.col("lib_mz") == 300.0)["row_id"].n_unique() == 1


def test_fit_set_with_a_cycle_matching_no_peak(tag):
    """A cycle whose scans have peaks but none on a fragment: observed all 0
    (float, like every other cycle's, or the cycles do not stack), fitted 0."""
    spectra = _run(empty_cycles={2})
    ids = _ids(spectra)
    tables, _ = m.fit_set(0, ids[ids["untag_prec"] == "AAAAK_2"], _context(spectra, tag, ids))
    observed = tables["observed"]
    assert observed.schema["observed"] == pl.Float64
    empty = observed.filter(pl.col("cycle") == 2)
    assert empty["observed"].to_list() == [0.0] * 5 and empty["fitted_nnls"].to_list() == [0.0] * 5
    stats = tables["fit_stats"].filter(pl.col("cycle") == 2).row(0, named=True)
    assert stats["n_peaks"] == 1 and stats["n_peaks_matched"] == 0
    assert tables["coeffs"].filter(pl.col("cycle") == 2)["coeff_huber"].to_list() == [0.0] * 3


def test_fit_set_lists_main_search_interferers(tag):
    spectra = _run()
    ids = _ids(spectra)
    window0 = [s.scan_num for s in spectra.ms2scans if s.ms1window[0] == 499]
    scan_coeffs = pl.DataFrame({
        "seq": [_seq("0"), f"({_TAG}-0)CCCCK({_TAG}-0)", f"({_TAG}-0)CCCCK({_TAG}-0)"],
        "z": [2.0] * 3, "coeff": [10.0, 3.0, 5.0], "spec_id": [window0[5], window0[4], window0[5]]})
    tables, _ = m.fit_set(0, ids[ids["untag_prec"] == "AAAAK_2"], _context(spectra, tag, ids, scan_coeffs))
    inter = tables["interferers"]
    assert inter["untag_prec"].to_list() == ["CCCCK_2"] and inter["coeff"].to_list() == [5.0]
    own = tables["main_search_coeffs"]
    assert own["coeff"].to_list() == [10.0] and own["cycle"].to_list() == [5]


def test_run_ms2_set_fit_writes_every_table(tag, tmp_path, monkeypatch):
    monkeypatch.setattr(config.args, "threads", 1, raising=False)
    spectra = _run()
    ids = _ids(spectra)
    scan_coeffs = pl.DataFrame({"seq": [_seq("0")], "z": [2.0], "coeff": [10.0],
                                "spec_id": [spectra.ms2scans[25].scan_num]})
    m.run_ms2_set_fit(ids, scan_coeffs, spectra, _Library(), tag, None, str(tmp_path), 0.01)
    folder = tmp_path / m.OUTPUT_FOLDER
    for name in ("sets", "channels", "library", "rows", "observed", "coeffs", "fit_stats", "peak_matches",
                 "scan_peaks", "interferers", "main_search_coeffs"):
        assert (folder / f"{name}.parquet").exists(), name
    # only the passing set
    assert pl.read_parquet(folder / "sets.parquet")["untag_prec"].to_list() == ["AAAAK_2"]
    assert "frag_name" in pl.read_parquet(folder / "library.parquet").columns
    # 4 windows x 7 cycles used; only the 499-501 window's scans have peaks
    assert pl.read_parquet(folder / "scan_peaks.parquet")["spec_id"].n_unique() == 7
    assert pl.read_parquet(folder / "fit_stats.parquet")["spec_ids"].list.len().to_list() == [4] * 7


def test_run_ms2_set_fit_does_nothing_without_a_tag_or_spectra(tag, tmp_path):
    m.run_ms2_set_fit(pd.DataFrame(), None, None, None, None, None, str(tmp_path), 0.01)
    m.run_ms2_set_fit(pd.DataFrame(), None, None, None, tag, None, str(tmp_path), 0.01)
    assert not os.path.exists(tmp_path / m.OUTPUT_FOLDER)
