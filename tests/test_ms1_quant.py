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
import polars as pl

from src.ms1_cor_channels import area, walk_to_local_max
from src.ms1_quant import add_ms1_quality, fill_ms1_quant_gaps, gauss_r2_joint, ms1_quality, ms1_quality_pass
from tests.models.test_experiment import default_experiment


def test_plex_area_sums_the_scan_radius_on_either_side_of_the_apex():
    x = np.array([1, 2, 5, 9, 4, 3, 1.])
    assert area(x, 3) == 5 + 9 + 4
    assert area(x, 3, area_radius=2) == 2 + 5 + 9 + 4 + 3
    # The apex stays area_radius scans in from the edges
    assert walk_to_local_max(np.array([9, 5, 4, 3, 2.]), 2, area_radius=2) == 2


SCANS = np.arange(100, 109)


def _ids(ms1_traces, apexes):
    return pd.DataFrame({
        "seq": [f"PEP{i}K" for i in range(len(ms1_traces))],
        "z": 2.0,
        "plexfittrace_spec_all": [SCANS if t is not None else None for t in ms1_traces],
        "plexfittrace_all": [np.asarray(t, dtype=float) if t is not None else None for t in ms1_traces],
        "ms1_apex_scan": apexes,
    })


def _ms2(seq, trace):
    return pl.DataFrame({"seq": seq, "z": 2.0, "Ms1_spec_id": SCANS, "coeff": trace}).filter(pl.col("coeff") > 0)


def test_gaussian_traces_fit_and_ragged_ones_fit_worse():
    peak = 1000 * np.exp(-0.5 * ((SCANS - 104) / 1.5) ** 2)
    ragged = np.array([0, 900, 0, 700, 50, 800, 0, 600, 0.])
    ids = _ids([peak, ragged, None], [104, 104, 0])
    dc = pl.concat([_ms2("PEP0K", peak / 10), _ms2("PEP1K", peak / 10)])
    r2 = gauss_r2_joint(ids, dc)
    assert r2[0] > 0.999
    assert r2[1] < 0.8
    assert np.isnan(r2[2])  # no MS1 fit window


def test_no_ms2_coefficients_means_no_fit():
    peak = 1000 * np.exp(-0.5 * ((SCANS - 104) / 1.5) ** 2)
    r2 = gauss_r2_joint(_ids([peak], [104]), _ms2("OTHERK", peak))
    assert np.isnan(r2[0])


def test_ms1_quant_fill_leaves_the_decoy_channels_qvalues_unscored():
    """A set found only in the decoy channel has no score or q-value: as 0 it
    would pass the run's FDR and be scored by the channel FDR and the protein FDR."""
    dat = pd.DataFrame({"is_decoy_channel": [False, True, True],
                        "Qvalue": [0.001, 0.001, np.nan],          # the last: decoy channel alone
                        "PredVal": [0.9, 0.9, np.nan],
                        "plex_Area": [5.0, np.nan, np.nan], "ms1_cor": [0.9, np.nan, 0.2],
                        "plexfittrace_all": [np.array([1.0, 2.0]), np.nan, None]})
    out = fill_ms1_quant_gaps(dat)
    assert out["Qvalue"].isna().tolist() == [False, False, True]
    assert out["PredVal"].isna().tolist() == [False, False, True]
    assert out["plex_Area"].tolist() == [5.0, 0.0, 0.0]                   # the rest as before
    assert out["ms1_cor"].tolist() == [0.9, 0.0, 0.2]
    assert not (out["Qvalue"] < 0.01).iloc[2]
    # the per-scan arrays: None where there is no quant, not 0
    assert out["plexfittrace_all"].iloc[0].tolist() == [1.0, 2.0]
    assert out["plexfittrace_all"].iloc[1] is None and out["plexfittrace_all"].iloc[2] is None


def test_ms1_quality_ranks_within_the_run_and_puts_no_ms1_quant_last():
    ids = pd.DataFrame({"PredVal": [0.9, 0.95, 0.99, 0.99],
                        "gauss_r2_joint": [0.5, 0.9, np.nan, 0.7],
                        "plexfitMS1_p": [0.8, 0.8, 0.8, 0.8],
                        "plex_snr": [1.0, 2.0, 3.0, 4.0],
                        "plex_Area": [10.0, 10.0, 10.0, 0.0]})
    qq = ms1_quality(ids)
    # percentiles: PredVal 1/4, 2/4, 3.5/4, 3.5/4; plexfitMS1_p all tied at 2.5/4;
    # plex_snr 1/4 .. 4/4; geometric mean of the three.  gauss_r2_joint (NaN in
    # row 3) is not used.
    g = lambda *p: np.prod(p) ** (1 / 3)
    assert np.allclose(qq, [g(1 / 4, 2.5 / 4, 1 / 4), g(2 / 4, 2.5 / 4, 2 / 4), g(3.5 / 4, 2.5 / 4, 3 / 4),
                            0.01 * g(3.5 / 4, 2.5 / 4, 1.0)])
    # ChannelScore, where the channel FDR was fitted, in place of PredVal: 4/4, 3/4, 2/4, 1/4
    assert np.allclose(ms1_quality(ids.assign(ChannelScore=[4.0, 3.0, 2.0, 1.0])),
                       [g(1.0, 2.5 / 4, 1 / 4), g(3 / 4, 2.5 / 4, 2 / 4), g(2 / 4, 2.5 / 4, 3 / 4),
                        0.01 * g(1 / 4, 2.5 / 4, 1.0)])
    assert np.allclose(ms1_quality(ids.assign(ChannelScore=np.nan)), qq)   # not fitted


def test_ms1_quality_pass_is_a_fixed_pearson_cut_on_quantified_ids():
    ids = pd.DataFrame({"plexfitMS1_p": [0.2, 0.49, 0.5, 0.9, 0.95],
                        "plex_Area": [5.0, 5.0, 5.0, 5.0, 0.0]})
    # >= 0.5 passes; a row with no MS1 quant fails whatever its Pearson
    assert ms1_quality_pass(ids).tolist() == [False, False, True, True, False]


def test_add_ms1_quality_ranks_within_the_filtered_ids_only():
    # rows 2-4 are not filtered IDs: a decoy, the decoy channel, q above the run's FDR
    ids = pd.DataFrame({"is_decoy": [False, False, True, False, False],
                        "is_decoy_channel": [False, False, False, True, False],
                        "Qvalue": [0.001, 0.002, 0.001, 0.001, 0.5],
                        "PredVal": [0.9, 0.8, 0.99, 0.99, 0.1],
                        "plexfitMS1_p": [0.8, 0.4, 0.9, 0.9, 0.9], "plex_snr": [2.0, 1.0, 9.0, 9.0, 9.0],
                        "plex_Area": [10.0, 10.0, 10.0, 10.0, 10.0]})
    out = add_ms1_quality(ids.copy(), default_experiment())
    assert np.allclose(out["MS1_quality"][:2], ms1_quality(ids[:2]))
    assert out["MS1_quality"][2:].isna().all()
    assert out["MS1_quality_pass"][:2].tolist() == [True, False] and out["MS1_quality_pass"][2:].isna().all()


def test_ms1_quant_leaves_the_decoy_channel_out_of_the_fit(monkeypatch):
    """The decoy channel is a null draw, not a sample: neither its rows nor its
    channel go into the MS1 plex fit."""
    from src import ms1_quant as quant
    from src.mass_tags import available_tags
    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    dat = pd.DataFrame({"seq": [f"(PSMtag_5plex-{c})AAAA" for c in (0, 4, 8)], "z": 2.0,
                        "channel": [0, 4, 8], "is_decoy": False, "is_decoy_channel": [False, False, True],
                        "Qvalue": 0.001})
    seen = {}

    def fake_fit(spectra, fdc, dc, **kwargs):
        seen["channels"], seen["tag"] = fdc["channel"].tolist(), kwargs["tag"]
        return pd.DataFrame(index=fdc.index)

    monkeypatch.setattr(quant.ms1_mod, "ms1_cor_channels", fake_fit)
    monkeypatch.setattr(quant, "process_ms1_quant", lambda dat, *args, **kwargs: dat)
    quant.ms1_quant(dat, None, None, mass_tag, None, None, 10e-6, 1.0, 0.01, default_experiment())
    assert seen["channels"] == [0, 4]
    assert seen["tag"].channel_names == ["0", "4"]


def test_ms1_quant_with_the_decoy_channel_fits_it_like_the_rest(monkeypatch):
    """The channel FDR's pass: the decoy channel's rows and channel both go into
    the fit, so the null gets MS1 evidence of its own."""
    from src import ms1_quant as quant
    from src.mass_tags import available_tags
    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    dat = pd.DataFrame({"seq": [f"(PSMtag_5plex-{c})AAAA" for c in (0, 4, 8)], "z": 2.0,
                        "channel": [0, 4, 8], "is_decoy": False, "is_decoy_channel": [False, False, True],
                        "Qvalue": 0.001})
    seen = {}

    def fake_fit(spectra, fdc, dc, **kwargs):
        seen["channels"], seen["tag"] = fdc["channel"].tolist(), kwargs["tag"]
        return pd.DataFrame(index=fdc.index)

    monkeypatch.setattr(quant.ms1_mod, "ms1_cor_channels", fake_fit)
    monkeypatch.setattr(quant, "process_ms1_quant", lambda dat, *args, **kwargs: dat)
    quant.ms1_quant(dat, None, None, mass_tag, None, None, 10e-6, 1.0, 0.01, default_experiment(), with_decoy_channel=True)
    assert seen["channels"] == [0, 4, 8]
    assert seen["tag"].channel_names == ["0", "4", "8"]


def test_the_decoy_channel_fit_must_be_on_the_quants_rows():
    """ms1_fit_with_decoy_channel copies the second pass's MS1 columns row by
    row, so the two quants have to be on the same rows in the same order."""
    import pytest
    from src.ms1_quant import ms1_fit_with_decoy_channel
    ids = pd.DataFrame({"untag_prec": ["A_2", "A_2"], "channel": [0, 8], "silac_channel": np.nan})
    with pytest.raises(ValueError, match="not the quant's"):
        ms1_fit_with_decoy_channel(ids, ids.iloc[::-1], None)


def test_the_quant_is_merged_by_precursor_channel_and_its_gaps_filled():
    """process_ms1_quant: each quantified row's values go to its own (untag_prec,
    channel, silac_channel), whatever order the quant came back in; a row not
    quantified gets 0, None for a per-scan array, and keeps its NaN q-value."""
    from src.ms1_quant import process_ms1_quant
    dat = pd.DataFrame({"untag_prec": ["P_2", "P_2", "Q_2"], "channel": [0, 4, 0], "silac_channel": np.nan,
                        "Qvalue": [0.001, 0.001, np.nan], "PredVal": [0.9, 0.9, np.nan]})
    quantified = dat.iloc[[1, 0]].reset_index(drop=True)
    quant = pd.DataFrame({"plex_Area": [40.0, 10.0], "plexfittrace_all": [np.array([4.0]), np.array([1.0])]})
    out = process_ms1_quant(dat, quantified, quant)
    assert out["plex_Area"].tolist() == [10.0, 40.0, 0.0]
    assert out["plexfittrace_all"].iloc[0].tolist() == [1.0] and out["plexfittrace_all"].iloc[2] is None
    assert np.isnan(out["Qvalue"].iloc[2]) and np.isnan(out["PredVal"].iloc[2])
