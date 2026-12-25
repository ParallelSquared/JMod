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
from src.fdr.fdr_precursor import score_precursors


def test_score_precursors_minimal_fixed(tmp_path, monkeypatch):
    # the importance table the scoring report plots
    from src.fdr import report
    plotted, plot = [], report.plot_feature_importance
    monkeypatch.setattr(report, "plot_feature_importance",
                        lambda importance, folder, **kw: (plotted.append(importance), plot(importance, folder, **kw)))
    # Need enough samples for 5-fold CV with iterative negative mining.  Targets
    # are separated from decoys as in a real run (higher coeff and features,
    # smaller errors), with overlap, so the model has something to learn and its
    # scores spread out; identical target and decoy distributions give every row
    # the same score, which no real run does.
    rng = np.random.default_rng(42)
    n = 60
    is_decoy = np.array([False, True] * (n // 2))
    shift = np.where(is_decoy, 0.0, 1.0)
    fdc = pd.DataFrame({
        "coeff": rng.uniform(0.5, 3.0, n) + 1.5 * shift,
        "is_decoy": is_decoy,
        "stripped_seq": [f"SEQ{i}" for i in range(n)],
        "rt_error": rng.uniform(0.0, 1.0, n) * (1.0 - 0.5 * shift),
        "mz_error": rng.uniform(0.0, 0.1, n) * (1.0 - 0.5 * shift),
        "feature1": rng.uniform(1.0, 5.0, n) + shift,
        "feature2": rng.uniform(1.0, 5.0, n) + shift,
    })

    out = score_precursors(
        fdc,
        model_type="xg",
        fdr_t=0.01,
        folder=str(tmp_path),  # ensures the plot-saving code runs
        target_decoy_ratio=1.0,
        output_level=1,
    )

    assert isinstance(out, pd.DataFrame)
    assert len(out) == len(fdc)
    # the same report as the plex-set scoring's, of the last iteration's model, in the run folder;
    # IDs vs Qvalue and the feature distributions only with --debug
    from src.fdr.report import ECDF_PLOT, HIST_PLOT, IDS_PLOT, IMPORTANCE_PLOT, SCORE_PLOT
    written = {p.name for p in tmp_path.iterdir()}
    assert {IMPORTANCE_PLOT, SCORE_PLOT} <= written
    assert not [name for name in written if "XGBoost" in name]           # no per-fold plots
    assert not {IDS_PLOT, ECDF_PLOT, HIST_PLOT} & written
    assert {"feature1", "feature2", "coeff_qbin"} <= set(plotted[0].index)


def _precursors(n, is_decoy):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"is_decoy": is_decoy, "stripped_seq": [f"SEQ{i}" for i in range(n)],
                         "rt_error": rng.uniform(0.0, 1.0, n), "mz_error": rng.uniform(0.0, 0.1, n),
                         "feature1": rng.uniform(1.0, 5.0, n) + np.where(is_decoy, 0.0, 1.0)})


def test_score_precursors_warns_with_few_decoys_and_still_scores(app_log):
    # as the channel FDR and the plex-set scoring do: coarse q-values, with a warning
    out = score_precursors(_precursors(60, np.array([False, True] * 30)), model_type="xg", target_decoy_ratio=1.0, output_level=1, fdr_t=0.01)
    assert out["Qvalue"].notna().all()
    assert any("only 30 decoy precursors; Qvalue is coarse" in r.getMessage() for r in app_log)


def test_score_precursors_without_decoys_still_scores_but_warns(app_log):
    # everything downstream needs a Qvalue, so it is not left out as the other models' are
    out = score_precursors(_precursors(30, np.zeros(30, bool)), model_type="xg", target_decoy_ratio=1.0, output_level=1, fdr_t=0.01)
    assert out["Qvalue"].notna().all()
    assert any("no decoy precursors; Qvalue is not an FDR estimate" in r.getMessage() for r in app_log)
    assert any("Precursor scoring: iteration 2 cannot be fitted: there are no decoys" in r.getMessage()
               for r in app_log)


def test_score_precursors_too_few_to_cross_validate_is_an_error():
    with pytest.raises(JModError, match="only 4 precursors"):
        score_precursors(_precursors(4, np.array([False, True] * 2)), model_type="xg", target_decoy_ratio=1.0, output_level=1, fdr_t=0.01)


def test_score_precursors_with_no_feature_that_varies_is_an_error():
    precursors = _precursors(30, np.array([False, True] * 15)).assign(feature1=1.0, rt_error=0.5, mz_error=0.1)
    with pytest.raises(JModError, match="no feature varies"):
        score_precursors(precursors, model_type="xg", target_decoy_ratio=1.0, output_level=1, fdr_t=0.01)


def test_score_precursors_trains_on_the_library_rt_and_im(monkeypatch):
    # the observed values less their errors, in place of the observed ones
    from src.fdr import fdr_precursor
    seen = {}
    real = fdr_precursor.fit_semi_supervised

    def recording(X, *args, **kwargs):
        seen["X"] = X.copy()
        return real(X, *args, **kwargs)

    monkeypatch.setattr(fdr_precursor, "fit_semi_supervised", recording)
    n = 60
    precursors = _precursors(n, np.array([False, True] * 30)).assign(
        rt=np.linspace(10, 40, n), prec_im=np.linspace(0.8, 1.2, n), im_error=0.01)
    score_precursors(precursors, model_type="xg", target_decoy_ratio=1.0, output_level=1, fdr_t=0.01)
    X = seen["X"]
    assert "predicted_rt_qbin" in X.columns and "predicted_im" in X.columns
    assert not {"rt", "prec_im", "predicted_rt"} & set(X.columns)
    assert X["predicted_im"].to_numpy() == pytest.approx(np.linspace(0.8, 1.2, n) - 0.01)
