"""Tests for the timePlex decoy time channel (src/tP_decoy.py) and the sibling-implied-RT helpers
(src/timeplex_implied.py)."""
import json

import numpy as np
import pandas as pd
import pytest

import src.config as config
from src.tP_decoy import (tP_decoy_tc, tP_decoy_mask, excluded_real_row, sibling_scores, report_and_drop,
                          SIBLING_SCORE_FEATURES)
from src.timeplex_implied import FragStore, implied_rt


@pytest.fixture
def tp3(monkeypatch):
    """3-channel timePlex with the tP_decoy channel on (it becomes time channel 3)."""
    monkeypatch.setattr(config.args, "tP_decoy_channel", True, raising=False)
    monkeypatch.setattr(config.args, "timeplex", True, raising=False)
    monkeypatch.setattr(config.args, "num_timeplex", 3, raising=False)


def _frame():
    # precursor P (target): real channels 0,1,2 with PredVal 5,1,3 and a tP_decoy row (channel 3);
    # precursor P decoy: real channels 0,1 and a tP_decoy row; precursor Q (target): channel 0 only.
    rows = [
        ("P", 0, 0, 5.0, 0.001, 0.10), ("P", 0, 1, 1.0, 0.500, 0.30), ("P", 0, 2, 3.0, 0.005, 0.20),
        ("P", 0, 3, 2.0, 0.900, 0.00),
        ("P", 1, 0, 0.5, 0.900, 0.05), ("P", 1, 1, 0.4, 0.900, 0.05), ("P", 1, 3, 0.1, 0.900, 0.00),
        ("Q", 0, 0, 4.0, 0.002, -0.10),
    ]
    df = pd.DataFrame(rows, columns=["untag_prec", "is_decoy", "time_channel", "PredVal", "Qvalue", "rt_error"])
    df["is_decoy"] = df["is_decoy"].astype(bool)
    df["seq"] = df["untag_prec"]
    df["coeff"] = df["PredVal"]
    return df


def test_training_weight_follows_the_number_of_real_time_channels(tp3, monkeypatch):
    from src.tP_decoy import tP_decoy_weight
    assert tP_decoy_weight() == 3.0                                   # no option given: 'auto'
    monkeypatch.setattr(config.args, "tP_decoy_weight", "auto", raising=False)
    assert tP_decoy_weight() == 3.0
    monkeypatch.setattr(config.args, "num_timeplex", 10, raising=False)
    assert tP_decoy_weight() == 10.0
    monkeypatch.setattr(config.args, "tP_decoy_weight", "1", raising=False)
    assert tP_decoy_weight() == 1.0                                   # one row one vote
    monkeypatch.setattr(config.args, "tP_decoy_weight", "2.5", raising=False)
    assert tP_decoy_weight() == 2.5
    monkeypatch.setattr(config.args, "tP_decoy_weight", "-1", raising=False)
    assert tP_decoy_weight() == 1.0                                   # nonsense falls back to one row one vote


def test_scorer_gets_the_weight_in_every_iteration(tp3, monkeypatch):
    """score_precursors hands the tP_decoy weight to the model in all three iterations, gives tP_decoy library decoys
    no weight, and passes no weights after the first iteration when the weight is 1."""
    import src.fdr_analysis as fa
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({"untag_prec": [f"P{i % 100}" for i in range(n)], "stripped_seq": [f"S{i % 100}" for i in range(n)],
                       "is_decoy": np.arange(n) % 2 == 1, "time_channel": np.arange(n) % 4,
                       "feat": rng.normal(size=n), "rt": 10.0, "rt_error": 0.0, "mz": 500.0, "coeff": 1.0, "tic": 1.0})
    ph = df.time_channel.to_numpy() == 3
    dec = df.is_decoy.to_numpy()
    seen = []

    def run_model(self, X, y, sample_weight=None, groups=None, train_mask=None):
        seen.append(None if sample_weight is None else np.array(sample_weight, float))
        return np.where(np.asarray(y) == 1, 0.9, 0.1) + 1e-6 * np.arange(len(y))

    def run_model_filtered(self, X, y, keep_mask, y_filtered, sample_weight=None, groups=None):
        seen.append(None if sample_weight is None else np.array(sample_weight, float))
        return np.where(np.asarray(y) == 1, 0.9, 0.1) + 1e-6 * np.arange(len(y))

    monkeypatch.setattr(fa.score_model, "run_model", run_model)
    monkeypatch.setattr(fa.score_model, "run_model_filtered", run_model_filtered)
    fa.score_precursors(df.copy(), target_decoy_ratio=1.0, model_type="xg")
    assert len(seen) == 3 and all(w is not None for w in seen)
    for w in seen:
        assert (w[ph & ~dec] == 3.0).all() and (w[ph & dec] == 0.0).all() and (w[~ph] == 1.0).all()

    seen.clear()
    monkeypatch.setattr(config.args, "tP_decoy_weight", "1", raising=False)
    fa.score_precursors(df.copy(), target_decoy_ratio=1.0, model_type="xg")
    assert (seen[0][ph & ~dec] == 1.0).all() and seen[1] is None and seen[2] is None


def test_channel_index_and_mask(tp3, monkeypatch):
    df = _frame()
    assert tP_decoy_tc() == 3
    np.testing.assert_array_equal(tP_decoy_mask(df), df.time_channel.to_numpy() == 3)
    monkeypatch.setattr(config.args, "tP_decoy_channel", False, raising=False)
    assert tP_decoy_tc() is None
    assert not tP_decoy_mask(df).any()


def test_off_without_timeplex(tp3, monkeypatch):
    monkeypatch.setattr(config.args, "timeplex", False, raising=False)
    assert tP_decoy_tc() is None


def test_excluded_real_row_is_weakest_real_channel(tp3):
    df = _frame()
    ph = tP_decoy_mask(df)
    ex = excluded_real_row(df, ph)
    assert ex[3] == 1                 # target P: weakest real channel is channel 1 (coeff 1.0, row 1)
    assert ex[6] == 5                 # decoy P: weakest of its real rows (0.4, row 5)
    assert np.all(ex[~ph] == -1)


def test_sibling_scores_counts_match_real_rows(tp3):
    df = _frame()
    ph = tP_decoy_mask(df)
    s = sibling_scores(df, ph)
    assert list(s.columns) == list(SIBLING_SCORE_FEATURES)
    # real target row in channel 0 sees channels 1 and 2: best 3.0, one confident (ch2), two siblings
    assert s.loc[0].tolist() == [3.0, 1.0, 2.0]
    # the tP_decoy target row sees all real channels but the weakest (ch1): channels 0 and 2
    assert s.loc[3].tolist() == [5.0, 2.0, 2.0]
    # same sibling count as a real row of a 3-channel precursor
    assert s.loc[3, "xsib_n_channels"] == s.loc[0, "xsib_n_channels"]
    # Q has no other channel
    assert s.loc[7].tolist() == [0.0, 0.0, 0.0]
    # tP_decoy rows are never siblings of real rows: the real decoy row in channel 0 sees only channel 1
    assert s.loc[4, "xsib_n_channels"] == 1.0


def test_report_and_drop_writes_rate_and_drops_rows(tp3, tmp_path):
    df = _frame()
    ph = tP_decoy_mask(df)
    out = report_and_drop(df, ph, str(tmp_path))
    assert len(out) == len(df) - ph.sum()
    assert not (out.time_channel == 3).any()
    rec = json.loads((tmp_path / "tP_decoy_check.json").read_text())
    assert rec["tP_decoy_time_channel"] == 3
    # one tP_decoy target row of an identified precursor (P); its PredVal 2.0 is below the 1% cut (3.0)
    assert rec["tP_decoy_rows_of_in_sample_precursors"] == 1
    assert rec["tP_decoy_rows_above_1pct_cut"] == 0
    assert rec["tP_decoy_rate"] == 0.0


def test_implied_rt_uses_confident_other_channels(tp3):
    df = _frame()
    ph = tP_decoy_mask(df)
    med = implied_rt(df, ph)
    assert med[0] == pytest.approx(0.20)      # ch0 sees confident ch2 (ch1 is not confident)
    assert med[2] == pytest.approx(0.10)      # ch2 sees confident ch0
    assert med[3] == pytest.approx(0.15)      # tP_decoy row: confident ch0 and ch2 (weakest ch1 excluded)
    assert np.isnan(med[7])                   # Q: no sibling


def test_fragstore_from_lists():
    fs = FragStore.from_lists([[1.0, 2.0], [], None, [3.0]])
    assert len(fs) == 4
    np.testing.assert_array_equal(fs[0], [1.0, 2.0])
    assert len(fs[1]) == 0 and len(fs[2]) == 0
    np.testing.assert_array_equal(fs[3], [3.0])


def test_fragstore_from_polars_reorders_rows():
    pl = pytest.importorskip("polars")
    lf = pl.DataFrame({"__fdc_idx": [10, 11, 12], "frag_mz": [[1.0], [2.0, 2.5], [3.0]]})
    fs = FragStore.from_polars(lf, "frag_mz", np.array([12, 10, 13]))
    np.testing.assert_array_equal(fs[0], [3.0])
    np.testing.assert_array_equal(fs[1], [1.0])
    assert len(fs[2]) == 0            # a frame row with no list row


def test_fragstore_leaves_out_the_split_window_peaks_of_the_window_above():
    pl = pytest.importorskip("polars")
    from src.ms2_unique_quant import WINDOW_ABOVE_FLAG as B
    lf = pl.DataFrame({"__fdc_idx": [10, 11, 12, 13],
                       "frag_mz": [[1.0, 1.5, 1.0], [2.0, 2.5], [3.0, 3.0], []],
                       "frag_names": pl.Series([[7, 9, 7 | B], [8, 9], [5 | B, 5], []], dtype=pl.List(pl.Int32))})
    fs = FragStore.from_polars(lf, "frag_mz", np.array([12, 10, 11, 13]), codes_col="frag_names")
    np.testing.assert_array_equal(fs[0], [3.0])            # wherever the flagged peak sits in the list
    np.testing.assert_array_equal(fs[1], [1.0, 1.5])
    np.testing.assert_array_equal(fs[2], [2.0, 2.5])       # no flagged peak: as it was
    assert len(fs[3]) == 0
    # without the codes the lists are taken whole
    np.testing.assert_array_equal(FragStore.from_polars(lf, "frag_mz", np.array([10]))[0], [1.0, 1.5, 1.0])
