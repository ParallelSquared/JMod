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

from src.utils.errors import JModError
from src.fdr.model import estimate_pep, score_model, target_decoy_qvalues


def test_score_model_minimal_fixed():
    # 12 samples, 2 classes
    X = pd.DataFrame({
        "feat1": np.arange(12),
        "feat2": np.arange(12, 24)
    })
    y = np.array([0, 1] * 6)  # 6 samples per class

    for model_type in ["rf", "lda", "nn"]:
        sm = score_model(model_type=model_type, n_splits=3)
        preds = sm.run_model(X, y)
        assert len(preds) == len(y)
        assert isinstance(preds, np.ndarray)

    # unsupported model type
    with pytest.raises(JModError, match="Unsupported model type"):
        sm = score_model("unsupported", n_splits=3)
        sm.run_model(X, y)


def test_score_model_xgboost_defaults_and_overrides(monkeypatch):
    import xgboost
    X = pd.DataFrame({"feat1": np.arange(12.0), "feat2": np.arange(12.0, 24.0)})
    y = np.array([0, 1] * 6)
    fits, real_train = [], xgboost.train

    def spy(params, dtrain, num_boost_round=10, **kwargs):
        fits.append((params["max_depth"], params["eta"], num_boost_round))
        return real_train(params, dtrain, num_boost_round=2, **kwargs)
    monkeypatch.setattr("src.fdr.model.xgb.train", spy)
    # by default the precursor scoring's: depth 10, 500 rounds
    score_model("xg", n_splits=3).run_model(X, y)
    assert set(fits) == {(10, 0.1, 500)}
    fits.clear()
    score_model("xg", max_depth=6, rounds=100, n_splits=3).run_model(X, y)
    assert set(fits) == {(6, 0.1, 100)}


def test_score_model_trains_on_the_mask_and_predicts_every_row(monkeypatch):
    import xgboost
    X = pd.DataFrame({"feat1": np.arange(30.0), "feat2": np.arange(30.0, 60.0)})
    y = np.array([0, 1] * 15)
    keep = np.arange(30) < 20
    trained, real_train = [], xgboost.train

    def spy(params, dtrain, **kwargs):
        trained.append(dtrain.num_row())
        return real_train(params, dtrain, num_boost_round=2)
    monkeypatch.setattr("src.fdr.model.xgb.train", spy)
    preds = score_model("xg", n_splits=5).run_model(X, y, train_mask=keep)
    assert sum(trained) == 4 * keep.sum() and len(preds) == len(y)          # each kept row in four folds' training


def _no_separation(n_targets=200, n_decoys=100, seed=0):
    """Targets and decoys drawn alike: no target can reach q <= TRAIN_Q."""
    rng = np.random.default_rng(seed)
    is_decoy = np.arange(n_targets + n_decoys) >= n_targets
    return pd.DataFrame({"a": rng.normal(size=is_decoy.size), "b": rng.normal(size=is_decoy.size)}), is_decoy


def test_fit_semi_supervised_keeps_the_last_fit_when_no_target_is_confident(monkeypatch, app_log):
    from src.fdr.model import N_ITERATIONS, fit_semi_supervised
    import xgboost
    fits, real_train = [], xgboost.train

    def spy(params, dtrain, **kwargs):
        fits.append(dtrain.num_row())
        return real_train(params, dtrain, **kwargs)
    monkeypatch.setattr("src.fdr.model.xgb.train", spy)
    X, is_decoy = _no_separation()
    score, q, importance = fit_semi_supervised(X, is_decoy, None, "xg", max_depth=2, rounds=5,
                                               name="Test scoring", unit="target row")
    assert len(fits) == 5                                                     # the first fit's folds only
    assert np.isfinite(score).all() and (q[~is_decoy] > 0.01).all()
    assert set(importance.index) == {"a", "b"}
    assert any(r.getMessage() == "Test scoring: iteration 2 cannot be fitted: no target row reached q <= 0.01 in "
               "iteration 1, so it has no targets to train on: the model does not tell targets from decoys on "
               "this run. Keeping iteration 1's scores" for r in app_log)
    assert N_ITERATIONS == 3


def test_fit_semi_supervised_without_decoys_keeps_the_first_fit(app_log):
    from src.fdr.model import fit_semi_supervised
    X, is_decoy = _no_separation(n_targets=50, n_decoys=0)
    fit_semi_supervised(X, is_decoy, None, "xg", max_depth=2, rounds=5, name="Test scoring")
    assert any("iteration 2 cannot be fitted: there are no decoys to train on" in r.getMessage() for r in app_log)


def test_target_decoy_qvalues_is_jmods_estimator():
    # ranked: T T D T D T -> (1 + decoys) / targets, then the minimum from below
    score = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    is_decoy = np.array([False, False, True, False, True, False])
    raw = np.array([1 / 1, 1 / 2, 2 / 2, 2 / 3, 3 / 3, 3 / 4])
    assert target_decoy_qvalues(score, is_decoy) == pytest.approx(np.minimum.accumulate(raw[::-1])[::-1])
    # by score: T(3) D(2) T(1)
    assert target_decoy_qvalues(np.array([1.0, 3.0, 2.0]), np.array([False, False, True]),
                                target_decoy_ratio=2.0) == pytest.approx([2.0, 2.0, 2.0])


def test_tied_scores_are_one_step_whatever_the_row_order():
    # three targets and a decoy at the top score, then a target: the tie counts
    # its decoy for every target in it, before or after it in the rows
    score = np.array([1.0, 1.0, 1.0, 1.0, 0.5])
    for is_decoy in (np.array([False, False, False, True, False]), np.array([True, False, False, False, False])):
        assert target_decoy_qvalues(score, is_decoy)[~is_decoy] == pytest.approx([2 / 4, 2 / 4, 2 / 4, 2 / 4])
    # T(3) T(2) D(2) T(1): the target tied with the decoy is 2/2, not 1/2 as
    # it would be counted before it; the lowest from below makes every one 2/3
    q = target_decoy_qvalues(np.array([3.0, 2.0, 2.0, 1.0]), np.array([False, False, True, False]))
    assert q == pytest.approx([2 / 3] * 4)


def test_estimate_pep_gives_tied_scores_one_value_whatever_the_row_order():
    # a decoy among four rows at the top score: each of them is that point's PEP
    score = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.5])
    peps = [estimate_pep(score, is_decoy) for is_decoy in
            (np.array([False, False, False, True, False, True]), np.array([True, False, False, False, True, False]))]
    for pep in peps:
        assert pep[:4] == pytest.approx([1 / 3] * 4)    # share 1/4: (1/4) / (3/4)
        assert pep[4:] == pytest.approx([1.0, 1.0])     # share 1/2: 1, at most 1
    assert peps[0] == pytest.approx(peps[1])


def test_estimate_pep_without_ties_is_unchanged():
    # distinct scores: one row a point, as the fit over the rows in score order
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    is_decoy = np.array([False, True, False, False, True])
    assert estimate_pep(score, is_decoy) == pytest.approx([0.0, 1 / 2, 1 / 2, 1 / 2, 1.0])


def test_target_decoy_qvalues_of_a_subset():
    score = np.array([6.0, 5.0, 4.0, 3.0])
    is_decoy = np.array([False, True, False, False])
    rows = np.array([True, False, True, True])            # the decoy left out
    q = target_decoy_qvalues(score, is_decoy, rows=rows)
    # as the rows ranked alone: no decoy, so 1/1, 1/2, 1/3, the lowest from below
    assert np.isnan(q[1]) and q[rows] == pytest.approx([1 / 3] * 3)
    assert q[rows] == pytest.approx(target_decoy_qvalues(score[rows], is_decoy[rows]))


def test_columns_with_no_information_are_left_out_and_logged(app_log):
    from src.fdr.model import informative_features
    X = pd.DataFrame({"a": [1.0, 2.0, np.nan], "constant": [3.0, 3.0, 3.0],
                      "empty": [np.nan] * 3, "n": [1.0, 2.0, 3.0]})
    kept = informative_features(X, "Test scoring")
    assert list(kept.columns) == ["a", "n"]
    assert any(r.getMessage() == "Test scoring: 2 features (2 left out, no information on this run: constant, empty)"
               for r in app_log)


def test_every_scoring_leaves_them_out_of_the_fit(monkeypatch):
    """fit_semi_supervised drops them itself, so the precursor, plex-set and
    channel scoring all do; the importance lists only what was fitted."""
    from src.fdr.model import fit_semi_supervised
    monkeypatch.setattr("src.fdr.model.N_ITERATIONS", 1)
    rng = np.random.default_rng(0)
    is_decoy = np.arange(300) >= 200
    X = pd.DataFrame({"signal": rng.normal(size=300) + np.where(is_decoy, 0.0, 2.0), "constant": 0.0})
    score, q, importance = fit_semi_supervised(X, is_decoy, None, "xg", max_depth=2, rounds=5)
    assert list(importance.index) == ["signal"] and len(score) == 300


def test_with_no_feature_left_nothing_is_fitted(app_log):
    from src.fdr.model import fit_semi_supervised
    X = pd.DataFrame({"constant": np.zeros(20)})
    assert fit_semi_supervised(X, np.arange(20) >= 10, None, "xg", max_depth=2, rounds=5, name="Test scoring") is None
    assert any("Test scoring: no feature varies on this run" in r.getMessage() for r in app_log)
