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

import numpy as np
import pandas as pd

from src import config
from src.quant import ms2_quant as m
from src.quant.jprism_outputs import FOLDER, JPrismTables
from src.quant.ms2_quant_fits import FITS_FILE, QuantFits
from tests.quant.test_ms2_quant import (APEX, _CHANNELS, _Library, _channel0, _ids, _run, _seq,  # noqa: F401
                                  tag)


def _tables(tmp_path, tag):
    (tmp_path / "outputs").mkdir(exist_ok=True)
    spectra = _run(_channel0)
    library = _Library([(_seq(c), k) for k, c in enumerate(_CHANNELS)])
    recorders = [QuantFits(str(tmp_path)), JPrismTables(str(tmp_path), spectra.ms2scans)]
    m.quantify_ms2(_ids(spectra), spectra, library, tag, None, 0.01, recorders=recorders)
    folder = tmp_path / "outputs" / FOLDER
    return (spectra, pd.read_parquet(tmp_path / "outputs" / FITS_FILE),
            *(pd.read_parquet(folder / f"{n}.parquet") for n in ("sets", "library", "scan_peaks")))


def test_sets(tag, tmp_path):
    """One row per fitted set: its channels, apex, the cycles about it and
    each one's scans, one per window."""
    spectra, _, sets, _, _ = _tables(tmp_path, tag)
    assert sets["untag_prec"].tolist() == ["AAAAR_2"]
    s = sets.iloc[0]
    assert list(s["channels"]) == [_seq(c) for c in _CHANNELS]
    assert s["apex_cycle"] == APEX
    assert list(s["cycles"]) == list(range(APEX - 2, APEX + 3)) and list(s["offsets"]) == [-2, -1, 0, 1, 2]
    by_id = {x.scan_num: x for x in spectra.ms2scans}
    for cycle_scans in s["spec_ids"]:
        assert len(cycle_scans) == len(s["windows"])
        # each window's scan: that window's
        assert [by_id[i].ms1window[0] for i in cycle_scans] == list(s["window_lo"])


def test_library(tag, tmp_path):
    """Every fragment the set uses (channel-specific: b3, b4 with isotope 1,
    b5; 3 channels), each in its row's m/z range."""
    _, _, _, library, _ = _tables(tmp_path, tag)
    assert len(library) == 5 * 3
    assert sorted(set(library["frag_name"])) == ["b3_1", "b3_1_iso1", "b4_1", "b4_1_iso1", "b5_1"]
    assert ((library["lib_mz"] >= library["row_lo"]) & (library["lib_mz"] <= library["row_hi"])).all()
    assert (library.loc[library["frag_name"].str.endswith("iso1"), "frag_iso"] == 1).all()


def test_the_observed_rebuilt_from_library_and_scan_peaks(tag, tmp_path):
    """Each row's peaks in the scans of its windows at the apex, summed: the
    fits file's observed value."""
    _, fits, sets, library, peaks = _tables(tmp_path, tag)
    s = sets.iloc[0]
    apex_scans = dict(zip(s["windows"], s["spec_ids"][list(s["offsets"]).index(0)]))
    rows = library.drop_duplicates("row").sort_values("row")
    observed = []
    for _, r in rows.iterrows():
        p = peaks[peaks["spec_id"].isin([apex_scans[w] for w in r["row_windows"]])]
        observed.append(p.loc[(p["mz"] >= r["row_lo"]) & (p["mz"] <= r["row_hi"]), "intensity"].sum())
    cs = fits[(fits["fit"] == "channel_specific") & (fits["offset"] == 0)].iloc[0]
    assert np.allclose(observed, cs["observed"])


def test_scan_peaks(tag, tmp_path):
    """Every peak of every scan the sets use, as the scan has them."""
    spectra, _, sets, _, peaks = _tables(tmp_path, tag)
    used = {i for cycle_scans in sets.iloc[0]["spec_ids"] for i in cycle_scans}
    # a scan with no peaks has no rows
    assert set(peaks["spec_id"]) == used & {x.scan_num for x in spectra.ms2scans if x.mz.size}
    scan = next(x for x in spectra.ms2scans if x.scan_num in used and x.mz.size)
    mine = peaks[peaks["spec_id"] == scan.scan_num]
    assert mine["mz"].tolist() == scan.mz.tolist() and mine["intensity"].tolist() == scan.intens.tolist()
    assert peaks["spec_id"].is_monotonic_increasing


def test_the_flags(monkeypatch, tmp_path):
    """No flag: nothing besides the quants; --write_ms2_quant_fits: the fits
    file; --prepare_for_JPrism: the fits file and the JPrism tables."""
    from src.run_jmod import _ms2_quant_recorders
    spectra = _run(_channel0)

    def kinds(fits, jprism):
        monkeypatch.setattr(config.args, "write_ms2_quant_fits", fits, raising=False)
        monkeypatch.setattr(config.args, "prepare_for_JPrism", jprism, raising=False)
        return [type(r).__name__ for r in _ms2_quant_recorders(str(tmp_path), spectra)]

    assert kinds(False, False) == []
    assert kinds(True, False) == ["QuantFits"]
    assert kinds(False, True) == ["QuantFits", "JPrismTables"]
