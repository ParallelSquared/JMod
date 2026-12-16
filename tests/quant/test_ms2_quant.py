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

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src import config
from src.quant import ms2_quant as m
from src.utils.frag_encoding import encode_frag_names


def test_build_rows_merges_fragments_within_tolerance():
    # 500 and 500.004 are 8 ppm apart: one row at 10 ppm; 600 its own
    row, M, lo, hi = m.build_rows(np.array([600.0, 500.0, 500.004]), [0, 0, 1], [1.0, 2.0, 3.0], 2, 10e-6)
    assert row.tolist() == [1, 0, 0]
    assert M.tolist() == [[2.0, 3.0], [1.0, 0.0]]
    assert np.all(np.diff(lo) > 0) and np.all(np.diff(hi) > 0)


def test_assign_peaks_inside_outside_and_overlap():
    lo, hi = np.array([99.0, 100.5]), np.array([101.0, 102.0])
    # 100.7 is in both ranges: the first row takes it
    assert m.assign_peaks([98.0, 100.0, 100.7, 101.5, 103.0], lo, hi).tolist() == [-1, 0, 0, 1, -1]
    assert m.assign_peaks([1.0], np.zeros(0), np.zeros(0)).tolist() == [-1]


def test_ion_code_clears_the_isotope():
    codes = encode_frag_names(["b3_1", "b3_1_iso1", "b3_1_iso2", "b4_1"])
    assert len(set(m.ion_code(codes).tolist())) == 2
    assert m.ion_code(codes)[0] == codes[0]


def _ms2(scan_num, rt, lo, hi, mz=(), intens=()):
    return SimpleNamespace(scan_num=scan_num, RT=rt, ms1window=np.array([lo, hi]), im_lo=None, im_hi=None,
                           mz=np.asarray(mz, dtype=float), intens=np.asarray(intens, dtype=float), mobility=None)


def test_scan_layout_cycles_and_windows():
    scans = [_ms2(n, n * 0.1, lo, lo + 2) for n, lo in [(2, 499), (3, 501), (5, 499), (6, 501)]]
    layout = m.ScanLayout(scans)
    assert layout.lo.tolist() == [499, 501]
    assert [s.tolist() for s in layout.scans] == [[0, 2], [1, 3]]
    assert layout.holding([500.0, 501.0, 600.0]).tolist() == [[True, False], [True, True], [False, False]]
    assert layout.nearest_cycle(0, 0.45) == 1


# ---------------------------------------------------------------------------
# A small run: PSMtag_5plex channels 0 and 4, 8 the decoy channel, 2 Th
# windows, the channels' precursors 2 Th apart.  The peptide is tagged at its N
# terminus only, so its b ions are channel-specific and its y ion is shared.
# ---------------------------------------------------------------------------

_TAG = "PSMtag_5plex"
_CHANNELS = ["0", "4", "8"]
_PREC = {"0": 500.0, "4": 502.0, "8": 504.0}
_WINDOWS = (499, 501, 503, 505, 599)
# (name, m/z in channel 0, the m/z step between channels, library intensity)
_FRAGS = [("y2_1", 400.0, 0.0, 0.9),
          ("b3_1", 600.0, 4.0, 1.0), ("b3_1_iso1", 601.00335, 4.0, 0.3),
          ("b4_1", 700.0, 4.0, 0.8), ("b4_1_iso1", 701.00335, 4.0, 0.25),
          ("b5_1", 800.0, 4.0, 0.6)]
APEX = 5


def _seq(c, tagged=True):
    return f"({_TAG}-{c})AAAAR" if tagged else "AAAAR"


class _Library:
    """The library entries of the given (sequence, channel index) pairs."""

    def __init__(self, entries):
        self.entries = entries
        self.key_to_idx = {(seq, 2.0): i for i, (seq, _) in enumerate(entries)}
        self.prec_mz = np.array([500.0 + 2 * k for _, k in entries])

    def get_spectrum(self, idx):
        k = self.entries[idx][1]
        return np.array([(mz + step * k, inten) for _, mz, step, inten in _FRAGS])

    def get_ordered_frag_codes(self, idx):
        return encode_frag_names([name for name, *_ in _FRAGS])


def _peaks(k, amount, scale=None):
    """Channel k's fragment peaks at *amount* (each ion's peaks times *scale*[ion])."""
    scale = scale or {}
    mz, it = [], []
    for name, mz0, step, inten in _FRAGS:
        mz.append(mz0 + step * k)
        it.append(amount * inten * scale.get(name.split("_iso")[0], 1.0))
    return mz, it


def _run(scans_of, n_cycles=11):
    """A run of n_cycles cycles: an MS1 scan, then a scan per window; the peaks
    of window lo's scan at cycle c are scans_of(lo, c)."""
    ms1, ms2, n = [], [], 0
    for c in range(n_cycles):
        ms1.append(SimpleNamespace(scan_num=n, RT=float(c)))
        n += 1
        for lo in _WINDOWS:
            mz, it = scans_of(lo, c)
            order = np.argsort(mz) if len(mz) else []
            ms2.append(_ms2(n, c + 0.001 * lo, lo, lo + 2, np.asarray(mz)[order], np.asarray(it)[order]))
            n += 1
    return SimpleNamespace(ms1scans=ms1, ms2scans=ms2)


def _ids(spectra, tagged=True, channels=_CHANNELS):
    ms1 = [s.scan_num for s in spectra.ms1scans]
    trace = np.array(ms1[APEX - 3:APEX + 4])           # MS1 quant's window, centred on the voted apex
    rows = [dict(seq=_seq(c, tagged), z=2.0, mz=_PREC[c], coeff=10.0 if c == "0" else 1.0, rt=float(APEX),
                 Ms1_spec_id=ms1[APEX], is_decoy=False, Qvalue=0.001, untag_prec="AAAAR_2",
                 plexfittrace_spec_all=trace) for c in channels]
    # a set that failed the FDR: not fitted, its quants null
    rows.append(dict(seq=f"({_TAG}-0)CCCCK", z=2.0, mz=600.0, coeff=5.0, rt=float(APEX), Ms1_spec_id=ms1[APEX],
                     is_decoy=False, Qvalue=0.5, untag_prec="CCCCK_2", plexfittrace_spec_all=None))
    return pd.DataFrame(rows)


@pytest.fixture
def tag(monkeypatch):
    from src.mass_tags import available_tags
    monkeypatch.setattr(config.args, "ppm", 10.0, raising=False)
    monkeypatch.setattr(config.args, "timeplex", False, raising=False)
    monkeypatch.setattr(config.args, "threads", 1, raising=False)
    return available_tags[_TAG].select_channels(["0", "4"]).with_decoy_channel()


def _quantify(spectra, ids, tag, library=None):
    library = library or _Library([(_seq(c), k) for k, c in enumerate(_CHANNELS)])
    return m.quantify_ms2(ids, spectra, library, tag, None, 0.01)


def _channel0(lo, c, extra=()):
    """Channel 0's b3, b4, b5 at 1x, 2x, 4x in its own window at the apex cycle
    (a Gaussian about it at the other cycles), plus *extra* (window, m/z, intensity)."""
    mz, it = [], []
    if lo == 499:
        mz, it = _peaks(0, 1000.0 * np.exp(-0.5 * ((c - APEX) / 1.5) ** 2), {"b3_1": 1, "b4_1": 2, "b5_1": 4})
    for w, x, i in extra:
        if w == lo and c == APEX:
            mz, it = mz + [x], it + [i]
    return mz, it


def test_the_quants_at_the_apex(tag):
    """Channel 0's ions at 1x, 2x and 4x: the median fragment intensity is the
    middle one; channel 4 and the decoy channel are fitted and have nothing."""
    spectra = _run(_channel0)
    out = _quantify(spectra, _ids(spectra), tag)
    by_seq = out.set_index("seq")
    median = by_seq["MS2_median_fragment_intensity"]
    assert median[_seq("0")] == pytest.approx(2000.0)
    assert median[_seq("4")] == 0.0 and median[_seq("8")] == 0.0          # the decoy channel too
    cs = by_seq["MS2_channel_specific_fit"]
    assert cs[_seq("0")] > 0 and cs[_seq("4")] == 0.0 and cs[_seq("8")] == 0.0
    # the set that failed the FDR: null
    assert np.isnan(by_seq.loc[f"({_TAG}-0)CCCCK", "MS2_median_fragment_intensity"])
    # rows and their order as they were
    assert out["seq"].tolist() == _ids(spectra)["seq"].tolist()


def test_a_fragment_counts_only_from_scans_that_can_make_it(tag):
    """A peak at channel 0's b3 in the 505-507 window, which holds none of
    channel 0's precursor isotopes, is not counted; in 501-503, which holds
    some, it is."""
    base = _run(_channel0)
    elsewhere = _run(lambda lo, c: _channel0(lo, c, extra=[(505, 600.0, 5e5)]))
    allowed = _run(lambda lo, c: _channel0(lo, c, extra=[(501, 600.0, 5e5)]))
    q = {name: _quantify(s, _ids(s), tag).set_index("seq").loc[_seq("0"), "MS2_channel_specific_fit"]
         for name, s in (("base", base), ("elsewhere", elsewhere), ("allowed", allowed))}
    assert q["elsewhere"] == pytest.approx(q["base"])
    assert q["allowed"] > q["base"]


def test_one_channel_uses_every_fragment(tag):
    """Label free: no tag, one channel, every fragment (the y ion too) fitted."""
    def scans_of(lo, c):
        if lo != 499:
            return [], []
        return _peaks(0, 1000.0 if c == APEX else 0.0, {"y2_1": 1, "b3_1": 2, "b4_1": 3, "b5_1": 9})

    spectra = _run(scans_of)
    ids = _ids(spectra, tagged=False, channels=["0"])
    out = m.quantify_ms2(ids, spectra, _Library([(_seq("0", tagged=False), 0)]), None, None, 0.01)
    # ions at 1x, 2x, 3x, 9x: the median of the four is 2.5x
    assert out.set_index("seq").loc["AAAAR", "MS2_median_fragment_intensity"] == pytest.approx(2500.0)


def test_skipped_without_spectra_on_timeplex_and_silac(tag, monkeypatch):
    spectra = _run(_channel0)
    ids = _ids(spectra)
    assert "MS2_median_fragment_intensity" not in m.quantify_ms2(ids, None, _Library([]), tag, None, 0.01).columns
    assert "MS2_median_fragment_intensity" not in m.quantify_ms2(ids, spectra, _Library([]), tag, object(), 0.01).columns
    monkeypatch.setattr(config.args, "timeplex", True, raising=False)
    assert "MS2_median_fragment_intensity" not in m.quantify_ms2(ids, spectra, _Library([]), tag, None, 0.01).columns
