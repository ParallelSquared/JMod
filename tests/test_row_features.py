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

import pandas as pd
import polars as pl
import pytest

from src.row_features import add_median_based_features, add_row_features
from tests.models.test_experiment import default_experiment


def test_add_median_based_features_basic():
    # minimal dummy dataframe
    df = pd.DataFrame({
        "untag_prec": ["A", "A", "B"],
        "channels_matched": [2, 2, 1],
        "m1": [10.0, 20.0, 30.0],
    })

    metric_columns = ["m1"]

    out = add_median_based_features(df, metric_columns)

    # basic: output must be DataFrame
    assert isinstance(out, pd.DataFrame)

    # check expected new columns exist
    assert "median_m1" in out.columns
    assert "diff_m1_from_median" in out.columns

    # check same number of rows
    assert len(out) == len(df)


def _kept_rows(seqs, time_channel=None):
    """get_large_prec's kept rows, with the columns add_row_features reads, and
    their list columns."""
    n = len(seqs)
    fdc = pd.DataFrame({"seq": seqs, "z": 2.0, "rt_error": 0.1, "mz_error": 1.0, "gof_stats": 0.1,
                        "scribe_scores": 1.0, "max_matched_residuals": 0.5, "manhattan_distances": 5.0,
                        "__fdc_idx": range(n)})
    if time_channel is not None:
        fdc["time_channel"] = time_channel
    list_cols = pl.DataFrame({"__fdc_idx": list(range(n)), "frag_errors": [[1.0]] * n,
                              "frag_mz": [[200.0]] * n, "frag_int": [[1.0]] * n})
    return fdc, list_cols


@pytest.fixture
def no_fragment_correlations(monkeypatch):
    """The fragment correlations read the spectra; not what these test."""
    monkeypatch.setattr("src.fragment_correlation.compute_fragment_correlations",
                        lambda fdc=None, **kwargs: pd.DataFrame(index=range(len(fdc))))


def test_a_tagged_timeplex_channel_is_time_and_tag_channel(no_fragment_correlations):
    from src.mass_tags import available_tags
    tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    fdc, list_cols = _kept_rows([f"(PSMtag_5plex-{c})AAAAK" for c in (0, 8, 0, 4)], [0.0, 0.0, 1.0, 1.0])
    out = add_row_features(fdc, list_cols, None, None, tag, None, True, None, 0.01, 1e-5, default_experiment())
    assert out["channel"].tolist() == ["0_0", "0_8", "1_0", "1_4"]
    assert out["is_decoy_channel"].tolist() == [False, True, False, False]   # the tag's decoy channel, in any time channel
    assert out["untag_prec"].tolist() == ["AAAAK_2"] * 4
    assert out["last_aa"].tolist() == ["K"] * 4 and out["seq_len"].tolist() == [5] * 4


def test_a_label_free_timeplex_channel_is_the_time_channel(no_fragment_correlations):
    fdc, list_cols = _kept_rows(["AAAAK", "AAAAK"], [0.0, 1.0])
    out = add_row_features(fdc, list_cols, None, None, None, None, True, None, 0.01, 1e-5, default_experiment())
    assert out["channel"].tolist() == [0.0, 1.0]
    assert not out["is_decoy_channel"].any() and out["silac_channel"].isna().all()


def test_a_single_channel_run_has_no_channel_comparisons(no_fragment_correlations):
    """Label-free: every precursor has one channel, so its set medians and
    frac_shared_intensity would say nothing; not computed.  A multiplexed run
    and a label-free timeplex one (its time channels) have them."""
    from src.mass_tags import available_tags
    compared = {"median_gof_stats", "diff_gof_stats_from_median", "frac_shared_intensity"}
    fdc, list_cols = _kept_rows(["AAAAK", "CCCCK"])
    out = add_row_features(fdc, list_cols, None, None, None, None, False, None, 0.01, 1e-5, default_experiment())
    assert not compared & set(out.columns)
    fdc, list_cols = _kept_rows(["AAAAK", "AAAAK"], [0.0, 1.0])
    assert compared <= set(add_row_features(fdc, list_cols, None, None, None, None, True, None, 0.01, 1e-5, default_experiment()).columns)
    tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"])
    fdc, list_cols = _kept_rows([f"(PSMtag_5plex-{c})AAAAK" for c in (0, 4)])
    assert compared <= set(add_row_features(fdc, list_cols, None, None, tag, None, False, None, 0.01, 1e-5, default_experiment()).columns)


def test_the_silac_channel_is_read_off_the_label(no_fragment_correlations):
    from src.mass_tags import available_tags
    fdc, list_cols = _kept_rows(["AAAAK(K_6C13-0)", "AAAAK(K_6C13-6)"])
    out = add_row_features(fdc, list_cols, None, None, None, available_tags["K_6C13"], False, None, 0.01, 1e-5, default_experiment())
    assert out["silac_channel"].tolist() == [0, 6]
    assert out["channel"].tolist() == [0, 0]                                  # no tag: label free
    assert out["untag_prec"].tolist() == ["AAAAK_2"] * 2
