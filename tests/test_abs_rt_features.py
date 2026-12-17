"""--abs_rt_features: the scoring model's absolute retention-time inputs (predicted RT, library RT) can be left out
of the second pass or of every pass; RT errors stay."""
import numpy as np
import pandas as pd
import pytest

from src import config
import src.fdr_analysis as fa


def _table(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"untag_prec": [f"P{i % 100}" for i in range(n)], "stripped_seq": [f"S{i % 100}" for i in range(n)],
                         "is_decoy": np.arange(n) % 2 == 1, "time_channel": np.arange(n) % 3,
                         "feat": rng.normal(size=n), "rt": rng.uniform(1, 30, n), "rt_error": rng.normal(0, 0.1, n),
                         "lib_rt": rng.uniform(1, 30, n), "mz": 500.0, "coeff": 1.0, "tic": 1.0})


@pytest.fixture
def seen(monkeypatch):
    cols = []

    def run_model(self, X, y, sample_weight=None, groups=None, train_mask=None):
        cols.append(list(X.columns))
        return np.where(np.asarray(y) == 1, 0.9, 0.1) + 1e-6 * np.arange(len(y))

    def run_model_filtered(self, X, y, keep_mask, y_filtered, sample_weight=None, groups=None):
        cols.append(list(X.columns))
        return np.where(np.asarray(y) == 1, 0.9, 0.1) + 1e-6 * np.arange(len(y))

    monkeypatch.setattr(fa.score_model, "run_model", run_model)
    monkeypatch.setattr(fa.score_model, "run_model_filtered", run_model_filtered)
    return cols


def test_default_keeps_the_absolute_rt_inputs(seen):
    fa.score_precursors(_table(), target_decoy_ratio=1.0, model_type="xg")
    assert len(seen) == 3
    for c in seen:
        assert "predicted_rt_qbin" in c and "lib_rt" in c and "rt_error" in c


def test_dropped_in_every_iteration_and_errors_stay(seen):
    fa.score_precursors(_table(), target_decoy_ratio=1.0, model_type="xg", drop_abs_rt=True)
    assert len(seen) == 3
    for c in seen:
        assert not any(x in c for x in ("rt", "predicted_rt", "predicted_rt_qbin", "lib_rt"))
        assert "rt_error" in c and "feat" in c and "mz_qbin" in c


@pytest.mark.parametrize("value, mode", [(None, "on"), ("on", "on"), ("off_second", "off_second"), ("OFF", "off"),
                                         ("nonsense", "on")])
def test_mode(monkeypatch, value, mode):
    monkeypatch.setattr(config.args, "abs_rt_features", value, raising=False)
    assert fa.abs_rt_mode() == mode
