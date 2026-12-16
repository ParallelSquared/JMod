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
import pytest
from scipy import optimize

from src.quant import ms2_quant as m
from src.quant.ms2_quant_fits import FITS_FILE, QuantFits
from tests.quant.test_ms2_quant import (APEX, _CHANNELS, _Library, _channel0, _ids, _run, _seq,  # noqa: F401
                                  tag)


def _fits(spectra, ids, tag, tmp_path):
    (tmp_path / "outputs").mkdir(exist_ok=True)
    library = _Library([(_seq(c), k) for k, c in enumerate(_CHANNELS)])
    out = m.quantify_ms2(ids, spectra, library, tag, None, 0.01, recorders=[QuantFits(str(tmp_path))])
    return out, pd.read_parquet(tmp_path / "outputs" / FITS_FILE)


def test_the_fits_file(tag, tmp_path):
    """One row per fit and cycle, apex +/- 2: the apex's rows give the quants
    in the IDs, and each row's design, observed and coefficients are its fit's."""
    spectra = _run(_channel0)
    out, fits = _fits(spectra, _ids(spectra), tag, tmp_path)
    # the set that passed the FDR only; the channel-specific fit and the 3
    # channel-specific ions (the shared y2 is not used)
    assert set(fits["untag_prec"]) == {"AAAAR_2"}
    assert sorted(set(fits["fit"])) == ["b3_1", "b4_1", "b5_1", "channel_specific"]
    assert sorted(set(fits["offset"])) == [-2, -1, 0, 1, 2]
    assert (fits["cycle"] - fits["offset"] == APEX).all()
    assert len(fits) == 4 * 5
    assert list(fits["channels"].iloc[0]) == [_seq(c) for c in _CHANNELS]

    apex = fits[fits["offset"] == 0].set_index("fit")
    by_seq = out.set_index("seq")
    cs = apex.loc["channel_specific"]
    assert list(cs["coeff"]) == pytest.approx(list(by_seq.loc[[_seq(c) for c in _CHANNELS],
                                                              "MS2_channel_specific_fit"]))
    # channel 0's ions at 1x, 2x, 4x: their coefficients, and the median in the IDs
    assert [apex.loc[i, "coeff"][0] for i in ("b3_1", "b4_1", "b5_1")] == pytest.approx([1000, 2000, 4000])
    assert by_seq.loc[_seq("0"), "MS2_median_fragment_intensity"] == pytest.approx(2000.0)
    # the design rebuilt from its entries: the coefficients fit the observed
    for _, f in fits.iterrows():
        A = np.zeros((len(f["row_mz"]), len(f["channels"])))
        A[f["design_row"], f["design_col"]] = f["design_value"]
        if f["fit"] != "channel_specific":
            assert A @ f["coeff"] == pytest.approx(f["observed"], rel=1e-6, abs=1e-6)
    # an ion's rows are its fragments': b3 at isotopes 0 and 1, in channels 0, 4, 8
    assert len(apex.loc["b3_1", "row_mz"]) == 6
    # away from the apex the signal falls off
    b4 = fits[fits["fit"] == "b4_1"].set_index("offset")["coeff"].map(lambda c: c[0])
    assert b4[0] > b4[1] > b4[2] and b4[0] > b4[-1] > b4[-2]


def test_the_fits_file_stops_at_the_run_end(tag, tmp_path):
    """Apex at cycle 5 of 7: cycle 7 does not exist, so offset +2 is left out."""
    spectra = _run(_channel0, n_cycles=7)
    ids = _ids(spectra)
    # the voted apex at cycle 5 (the usual 7-scan trace would be cut by the run end)
    ids["plexfittrace_spec_all"] = [np.array([spectra.ms1scans[APEX].scan_num])] * len(ids)
    _, fits = _fits(spectra, ids, tag, tmp_path)
    assert set(fits["cycle"] - fits["offset"]) == {APEX}
    assert sorted(set(fits["offset"])) == [-2, -1, 0, 1]


def test_the_median_fragment_quant_rebuilt_from_the_file(tag, tmp_path):
    """Refit each ion at the apex from its design and observed values, take
    each channel's median over the ions with fragments in it: the IDs' value."""
    spectra = _run(_channel0)
    out, fits = _fits(spectra, _ids(spectra), tag, tmp_path)
    ions = fits[(fits["offset"] == 0) & (fits["fit"] != "channel_specific")]
    channels = list(ions["channels"].iloc[0])
    per_channel = {k: [] for k in range(len(channels))}
    for _, f in ions.iterrows():
        A = np.zeros((len(f["row_mz"]), len(channels)))
        A[f["design_row"], f["design_col"]] = f["design_value"]
        coeff = optimize.nnls(A, np.asarray(f["observed"]))[0]
        assert coeff == pytest.approx(f["coeff"])
        for k in set(f["design_col"]):
            per_channel[k].append(coeff[k])
    by_seq = out.set_index("seq")["MS2_median_fragment_intensity"]
    for k, seq in enumerate(channels):
        assert np.median(per_channel[k]) == pytest.approx(by_seq[seq], abs=1e-9)


def test_no_fits_file_without_the_recorder(tag, tmp_path):
    """Without fits (the flag off) nothing is written."""
    (tmp_path / "outputs").mkdir()
    spectra = _run(_channel0)
    library = _Library([(_seq(c), k) for k, c in enumerate(_CHANNELS)])
    m.quantify_ms2(_ids(spectra), spectra, library, tag, None, 0.01)
    assert not (tmp_path / "outputs" / FITS_FILE).exists()
