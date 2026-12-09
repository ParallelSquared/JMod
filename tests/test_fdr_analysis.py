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
import os
import types
import pytest

from src.utils.errors import JModError
from src.utils.io.read_output import MainSearchFiles, MainSearchRows
from src.fdr.model import score_model, target_decoy_qvalues
from src.fdr.fdr_precursor import score_precursors
from src.fdr.fdr_protein import compute_protein_FDR
from src.fdr_analysis import (add_median_based_features, process_data,
                               id_counts, id_table_lines, report_id_counts,
                               fill_ms1_quant_gaps,
                               area, walk_to_local_max, gauss_r2_joint, ms1_quality, ms1_quality_pass)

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

def test_score_precursors_minimal_fixed(tmp_path):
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
    )

    assert isinstance(out, pd.DataFrame)
    assert len(out) == len(fdc)
    # the same report as the plex-set scoring's, of the last iteration's model, in scoring/
    from src.fdr.report import ECDF_PLOT, FEATURE_IMPORTANCE_FILE, FOLDER, HIST_PLOT, IDS_PLOT, SCORE_PLOT
    written = {p.name for p in (tmp_path / FOLDER).iterdir()}
    assert {FEATURE_IMPORTANCE_FILE, "feature_importance.png", IDS_PLOT, SCORE_PLOT, ECDF_PLOT, HIST_PLOT} <= written
    assert not [name for name in written if "XGBoost" in name]           # no per-fold plots
    importance = pd.read_csv(tmp_path / FOLDER / FEATURE_IMPORTANCE_FILE, index_col="feature")
    assert {"feature1", "feature2", "coeff_qbin"} <= set(importance.index)


def _precursors(n, is_decoy):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"is_decoy": is_decoy, "stripped_seq": [f"SEQ{i}" for i in range(n)],
                         "rt_error": rng.uniform(0.0, 1.0, n), "mz_error": rng.uniform(0.0, 0.1, n),
                         "feature1": rng.uniform(1.0, 5.0, n) + np.where(is_decoy, 0.0, 1.0)})


def test_score_precursors_warns_with_few_decoys_and_still_scores(app_log):
    # as the channel FDR and the plex-set scoring do: coarse q-values, with a warning
    out = score_precursors(_precursors(60, np.array([False, True] * 30)), model_type="xg", target_decoy_ratio=1.0)
    assert out["Qvalue"].notna().all()
    assert any("only 30 decoy precursors; Qvalue is coarse" in r.getMessage() for r in app_log)


def test_score_precursors_without_decoys_still_scores_but_warns(app_log):
    # everything downstream needs a Qvalue, so it is not left out as the other models' are
    out = score_precursors(_precursors(30, np.zeros(30, bool)), model_type="xg", target_decoy_ratio=1.0)
    assert out["Qvalue"].notna().all()
    assert any("no decoy precursors; Qvalue is not an FDR estimate" in r.getMessage() for r in app_log)
    assert any("Precursor scoring: iteration 2 cannot be fitted: there are no decoys" in r.getMessage()
               for r in app_log)


def test_score_precursors_too_few_to_cross_validate_is_an_error():
    with pytest.raises(JModError, match="only 4 precursors"):
        score_precursors(_precursors(4, np.array([False, True] * 2)), model_type="xg", target_decoy_ratio=1.0)


def test_target_decoy_qvalues_is_jmods_estimator():
    # ranked: T T D T D T -> (1 + decoys) / targets, then the minimum from below
    score = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    is_decoy = np.array([False, False, True, False, True, False])
    raw = np.array([1 / 1, 1 / 2, 2 / 2, 2 / 3, 3 / 3, 3 / 4])
    assert target_decoy_qvalues(score, is_decoy) == pytest.approx(np.minimum.accumulate(raw[::-1])[::-1])
    # by score: T(3) D(2) T(1)
    assert target_decoy_qvalues(np.array([1.0, 3.0, 2.0]), np.array([False, False, True]),
                                target_decoy_ratio=2.0) == pytest.approx([2.0, 2.0, 2.0])


def test_target_decoy_qvalues_of_a_subset():
    score = np.array([6.0, 5.0, 4.0, 3.0])
    is_decoy = np.array([False, True, False, False])
    rows = np.array([True, False, True, True])            # the decoy left out
    q = target_decoy_qvalues(score, is_decoy, rows=rows)
    # as the rows ranked alone: no decoy, so 1/1, 1/2, 1/3, the lowest from below
    assert np.isnan(q[1]) and q[rows] == pytest.approx([1 / 3] * 3)
    assert q[rows] == pytest.approx(target_decoy_qvalues(score[rows], is_decoy[rows]))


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


def test_process_data_creates_output_files(tmp_path, monkeypatch):
    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")  # create file
    (tmp_path.parent / "outputs").mkdir(exist_ok=True)

    spectra = None
    library = None

    # get_large_prec's four outputs: the kept rows (one per precursor), their list
    # columns, and the main-search rows MS1 quant reads, over a real batch parquet
    fdc = pd.DataFrame({
        "seq": ["AAAA", "BBBB"],
        "z": [2.0, 2.0],
        "rt": [10.0, 20.0],
        "mz": [500.0, 600.0],
        "rt_error": [0.1, -0.2],
        "mz_error": [5, -10],
        "gof_stats": [0.1, 0.2],
        "scribe_scores": [1, 2],
        "max_matched_residuals": [0.5, 0.8],
        "manhattan_distances": [5, 6],
        "frac_lib_int": [1, 1],
        "file_name": ["f", "f"],
        "time_channel": [0, 0],
        "silac_channel": [np.nan, np.nan],
        "is_decoy": [False, False],
        "stripped_seq": ["AAAA", "BBBB"],
        "__fdc_idx": [0, 1],
    })
    fdc_list_cols = pl.DataFrame({
        "__fdc_idx": [0, 1],
        "frag_errors": [[1.0, 2.0], [2.0, 3.0]],
        "frag_mz": [[100.0, 200.0], [150.0]],
        "frag_int": [[1.0, 2.0], [3.0]],
    })
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    dc_cols = ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"]
    pl.DataFrame({"seq": ["AAAA", "BBBB"], "z": [2.0, 2.0], "coeff": [1.0, 2.0], "rt": [10.0, 20.0],
                  "Ms1_spec_id": [1, 2], "spec_id": [1, 2]}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), dc_cols, ["seq", "z"])
    monkeypatch.setattr("src.fdr_analysis.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))

    monkeypatch.setattr("src.fdr_analysis.score_precursors",
                        lambda fdc, *args, **kwargs: fdc.assign(
                            PredVal=[0.5, 0.7],
                            Qvalue=[0.01, 0.02],
                        ))

    monkeypatch.setattr("src.fdr_analysis.ms1_quant",
                        lambda *args, **kwargs: args[0].assign(plex_Area=[100.0, 0.0], plex_bg=[5.0, 5.0],
                                                               plex_snr=[20.0, 0.0], plexfitMS1_p=[0.9, 0.1],
                                                               # no MS1 fit window
                                                               plexfittrace_spec_all=[None, None],
                                                               plexfittrace_all=[None, None], ms1_apex_scan=[0, 0]))

    monkeypatch.setattr("src.fdr_analysis.compute_protein_FDR",
                        lambda df, results_folder=None, **kwargs: df.assign(
                            Protein_Qvalue=1.0,
                            protein="P12345"
                        ))

    monkeypatch.setattr(
        "src.fdr_analysis.unstring_floats",
        lambda x: x if isinstance(x, list) else [1.0, 2.0]
    )

    process_data([str(dummy_file)], spectra, library,
                 ms1_tol=20e-6, rt_tol=1.0, im_tol=0.01, target_decoy_ratio=1.0)

    expected_files = [
        "outputs/all_precursors.parquet",
        "filtered_precursors.parquet",
        "outputs/all_IDs_filtered.parquet",
    ]

    for fname in expected_files:
        assert (tmp_path.parent / fname).exists()
    # Label-free: each precursor's own PredVal and Qvalue
    written = pd.read_parquet(tmp_path.parent / "outputs/all_IDs_filtered.parquet")
    assert written["Qvalue"].tolist() == [0.01, 0.02] and written["PredVal"].tolist() == [0.5, 0.7]
    # gauss_r2_joint in all_precursors.parquet; MS1_quality only with the filtered IDs
    assert "gauss_r2_joint" in pd.read_parquet(tmp_path.parent / "outputs/all_precursors.parquet").columns
    assert "MS1_quality" not in pd.read_parquet(tmp_path.parent / "outputs/all_precursors.parquet").columns
    assert "MS1_quality" in pd.read_parquet(tmp_path.parent / "filtered_precursors.parquet").columns
    assert "MS1_quality" in pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet").columns


def test_id_counts_and_summary_leave_out_the_decoy_channel(tmp_path):
    df = pd.DataFrame({
        "file_name": ["A"] * 4, "channel": [0, 0, 8, 8], "silac_channel": [0] * 4,
        "Qvalue": [0.001, 0.002, 0.001, 0.002], "PredVal": [0.9, 0.8, 0.9, 0.8],
        "is_decoy": [False] * 4, "is_decoy_channel": [False, False, True, True],
        "protein": ["P1", "P2", "P1", "P2"], "untag_prec": ["p1", "p2", "p1", "p2"],
    })
    report_id_counts(compute_protein_FDR(df, target_decoy_ratio=1.0), str(tmp_path))
    # the precursors at Qvalue; too few proteins for a protein FDR
    assert [line.split() for line in (tmp_path / "Summary.txt").read_text().splitlines()] == [
        ["IDs", "at", "1%", "FDR,", "A"],
        ["channel", "Precursors", "Proteins"],
        ["0", "2", "0"],
        ["total", "2", "0"]]                                                   # no channel 8


def test_the_log_has_the_run_level_ids_and_summary_the_channel_ones_too(tmp_path, app_log):
    df = pd.DataFrame({"file_name": "A", "channel": [0, 4], "silac_channel": np.nan, "is_decoy": False,
                       "untag_prec": ["p0", "p1"], "protein": ["P0", "P1"],
                       "Qvalue": [0.001, 0.001], "Channel_Qvalue": [0.001, 0.5],
                       "Protein_Qvalue": [0.001, 0.001], "Protein_Channel_Qvalue": [0.001, 0.5]})
    report_id_counts(df, str(tmp_path))
    logged = [r.getMessage().split() for r in app_log if r.getMessage().strip()]
    assert ["channel", "Precursors", "Proteins"] in logged and ["total", "2", "2"] in logged
    assert not any("chan" in line for line in logged)
    summary = [line.split() for line in (tmp_path / "Summary.txt").read_text().splitlines()]
    assert summary[2] == ["channel", "Q", "chan", "Q", "Q", "chan", "Q"]
    assert summary[-1] == ["total", "2", "1", "2", "1"]

        
def test_compute_protein_FDR_minimal(monkeypatch, tmp_path):
    df = pd.DataFrame({
        "file_name": ["A", "A"],
        "channel": [1, 1],
        "silac_channel": [0, 0],
        "Qvalue": [0.005, 0.005],
        "PredVal": [0.9, 0.8],
        "is_decoy": [False, True],
        "protein": ["P1", "DECOY_P1"],
        "untag_prec": ["p1", "p2"],
    })

    out = compute_protein_FDR(df, target_decoy_ratio=1.0)

    assert isinstance(out, pd.DataFrame)
    assert "Protein_Qvalue" in out.columns  # main thing it produces
    assert out.shape[0] == 2  # still same number of rows


def test_compute_protein_FDR_ranks_by_the_plex_set_when_there_is_one():
    # each protein by its best plex set: every channel of a set has its PredVal and Qvalue
    df = pd.DataFrame({"file_name": "A", "channel": [0, 4, 0], "silac_channel": np.nan,
                       "Qvalue": [0.001, 0.001, 0.5], "PredVal": [0.9, 0.9, 0.2],
                       "is_decoy": [False, False, True], "protein": ["P1", "P1", "P1"],
                       "untag_prec": ["p1", "p1", "d1"]})
    out = compute_protein_FDR(df, target_decoy_ratio=1.0)
    # the decoy set fails its Qvalue, so only the target protein is ranked: 1 / 1
    assert out["Protein_Qvalue"].tolist() == pytest.approx([1.0, 1.0, 1.0])


def _counted(file_name, channels, silac_channels=None):
    """IDs that pass everything."""
    n = len(channels)
    df = pd.DataFrame({"file_name": file_name, "channel": channels,
                       "silac_channel": silac_channels if silac_channels is not None else [np.nan] * n,
                       "is_decoy": False, "Qvalue": 0.001,
                       "Protein_Qvalue": 0.001, "untag_prec": [f"p{i}" for i in range(n)],
                       "protein": [f"P{i}" for i in range(n)]})
    return df


def test_id_table_label_free_is_one_level():
    lines = id_table_lines(id_counts(_counted("C:/data/run.mzML", [0, 0, 0])))
    assert lines == ["IDs at 1% FDR, run.mzML",
                     "channel   Precursors   Proteins",
                     "      0            3          3",
                     "  total            3          3"]


def test_id_table_sorts_the_channels_as_numbers_and_splits_timeplex():
    table = id_counts(_counted("f", ["1_4", "0_12", "0_4", "0_4"]))
    lines = id_table_lines(table, timeplex=True)
    rows = [line.split() for line in lines[2:]]
    assert lines[1].split() == ["time", "channel", "Precursors", "Proteins"]
    assert rows == [["0", "4", "2", "2"], ["0", "12", "1", "1"], ["1", "4", "1", "1"], ["total", "4", "4"]]


def test_id_counts_run_and_channel_fdr_levels():
    # Every set passes its Qvalue; p2 not its channel.  P0 is in the run
    # and the channel, P1 in the run but not the channel, P2 in the channel but
    # not the run
    df = pd.DataFrame({"file_name": "f", "channel": 0, "silac_channel": np.nan, "is_decoy": False,
                       "untag_prec": ["p0", "p1", "p2"], "protein": ["P0", "P1", "P2"],
                       "Qvalue": [0.001, 0.001, 0.001], "Channel_Qvalue": [0.001, 0.001, 0.5],
                       "Protein_Qvalue": [0.001, 0.001, 0.5], "Protein_Channel_Qvalue": [0.001, 0.5, 0.001]})
    table = id_counts(df)
    assert [label for _, label in table.columns] == ["Q", "chan Q"] * 2
    assert table.iloc[0].tolist() == [3, 2, 2, 1]
    # without a fitted channel FDR, no such column
    assert "chan Q" not in {label for _, label in id_counts(df.assign(Channel_Qvalue=np.nan)).columns}


def test_id_table_one_per_file_and_silac():
    df = pd.concat([_counted("a", [0, 0, 0], [0.0, 1.0, np.nan]),
                    _counted("b", [4], [0.0])])
    lines = id_table_lines(id_counts(df), silac=True)
    assert [line for line in lines if line.startswith("IDs")] == [
        "IDs at 1% FDR, a", "IDs at 1% FDR, b"]
    assert lines[1].split() == ["channel", "SILAC", "Precursors", "Proteins"]
    assert [line.split()[:2] for line in lines[2:5]] == [["0", "0"], ["0", "1"], ["0", "-"]]   # no label: "-"
    assert id_table_lines(id_counts(df.iloc[:0])) == ["IDs at 1% FDR: none"]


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


def test_full_parquet_keeps_types_and_stringifies_mixed_columns(tmp_path):
    """_write_full_parquet: list and numeric columns keep their types; a column mixing
    numbers and strings is written as strings, nulls kept."""
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    from src.fdr_analysis import _write_full_parquet
    df = pd.DataFrame({
        "seq": ["PEPTIDEK", "PEPTIDER", "PEPK"],
        "coeff": [1.5, 2.0, np.nan],
        "is_decoy": [False, True, False],
        "frag_errors": [np.array([1.0, 2.0]), None, np.array([3.0])],
        "mixed": pd.Series([0, "235502.4;189496.8", np.nan], dtype=object),
    })
    path = tmp_path / "precursors.parquet"
    _write_full_parquet(df, str(path))
    t = pq.read_table(path)
    assert t.schema.field("coeff").type == pa.float64()
    assert t.schema.field("is_decoy").type == pa.bool_()
    assert pa.types.is_list(t.schema.field("frag_errors").type)
    assert t.schema.field("mixed").type == pa.string()
    assert t.column("mixed").to_pylist() == ["0", "235502.4;189496.8", None]
    assert t.column("frag_errors").to_pylist() == [[1.0, 2.0], None, [3.0]]


def test_process_data_flags_and_filters_the_decoy_channel(tmp_path, monkeypatch):
    """The tag's empty channel is scored like any other, so it is in
    all_precursors with is_decoy_channel set, but it is never an identification:
    out of the filtered IDs, which is what the combined results and the MBR
    library are built from."""
    from src.mass_tags import available_tags

    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    assert mass_tag.decoy_channel == "8"
    seqs = [f"(PSMtag_5plex-{c})AAAA" for c in (0, 8)] + [f"(PSMtag_5plex-{c})BBBB" for c in (0, 8)]

    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")
    (tmp_path.parent / "outputs").mkdir(exist_ok=True)

    # get_large_prec's four outputs, the main-search rows over a real batch parquet
    fdc = pd.DataFrame({
        "seq": seqs,
        "z": [2.0] * 4,
        "rt": [10.0] * 4,
        "mz": [500.0] * 4,
        "rt_error": [0.1] * 4,
        "mz_error": [5] * 4,
        "gof_stats": [0.1] * 4,
        "scribe_scores": [1] * 4,
        "max_matched_residuals": [0.5] * 4,
        "manhattan_distances": [5] * 4,
        "frac_lib_int": [1] * 4,
        "file_name": ["f"] * 4,
        "time_channel": [0] * 4,
        "silac_channel": [np.nan] * 4,
        "is_decoy": [False] * 4,
        "stripped_seq": ["AAAA", "AAAA", "BBBB", "BBBB"],
        "__fdc_idx": [0, 1, 2, 3],
    })
    fdc_list_cols = pl.DataFrame({
        "__fdc_idx": [0, 1, 2, 3],
        "frag_errors": [[1.0, 2.0]] * 4,
        "frag_mz": [[200.0, 300.0]] * 4,
        "frag_int": [[1.0, 2.0]] * 4,
    })
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    dc_cols = ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"]
    pl.DataFrame({"seq": seqs, "z": [2.0] * 4, "coeff": [1.0] * 4, "rt": [10.0] * 4,
                  "Ms1_spec_id": [1] * 4, "spec_id": [1] * 4}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), dc_cols, ["seq", "z"])
    monkeypatch.setattr("src.fdr_analysis.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))
    # A 2-channel tag: the plex sets are scored, every row (the decoy channel's
    # too) getting its set's PredVal and Qvalue.  The scoring needs spectra; not
    # what this tests
    monkeypatch.setattr("src.fdr_analysis._plex_set_scores",
                        lambda rows, *args, **kwargs: (pd.Series(0.9, index=rows.index),
                                                       pd.Series(0.001, index=rows.index)))
    monkeypatch.setattr("src.fdr_analysis.ms1_quant",
                        lambda *args, **kwargs: args[0].assign(plex_Area=100.0, plex_bg=5.0, plex_snr=20.0,
                                                               plexfitMS1_p=0.9, plexfittrace_spec_all=None,
                                                               plexfittrace_all=None, ms1_apex_scan=0))
    # The channel FDR needs spectra; not what this tests
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.fdr_analysis.compute_protein_FDR",
                        lambda df, results_folder=None, **kwargs: df.assign(Protein_Qvalue=1.0,
                                                                            protein="P12345"))
    monkeypatch.setattr("src.fdr_analysis.unstring_floats",
                        lambda x: x if isinstance(x, list) else [1.0, 2.0])

    process_data([str(dummy_file)], None, None, ms1_tol=20e-6, rt_tol=1.0, im_tol=0.01,
                 target_decoy_ratio=1.0, mass_tag=mass_tag)

    all_ids = pd.read_parquet(tmp_path.parent / "outputs/all_precursors.parquet")
    assert dict(zip(all_ids["channel"], all_ids["is_decoy_channel"])) == {0: False, 8: True}
    filtered = pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet")
    assert filtered["channel"].tolist() == [0, 0]
    assert "is_decoy_channel" in pd.read_parquet(tmp_path.parent / "outputs/all_IDs_filtered.parquet").columns


def test_process_data_plexset_scoring_reads_the_main_search_rows(tmp_path, monkeypatch):
    """With 2 or more real channels the plex sets are scored, and the elution
    features read the per-scan coefficients.  get_large_prec hands
    those over as a MainSearchRows reader, not a frame: process_data must read
    them for the scored precursors (it once passed the reader on, and every
    tagged run failed in channel_traces).  The real set_features runs here; only
    the model fit is replaced."""
    from types import SimpleNamespace
    from src import config
    from src.fdr import fdr_plexset
    from src.mass_tags import available_tags

    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    seqs = [f"(PSMtag_5plex-{c})AAAA" for c in (0, 4, 8)]

    dummy_file = tmp_path / "input.mzML"
    dummy_file.write_text("dummy")
    (tmp_path.parent / "outputs").mkdir(exist_ok=True)
    fdc = pd.DataFrame({
        "seq": seqs, "z": [2.0] * 3, "rt": [10.0] * 3, "mz": [500.0, 502.0, 504.0],
        "rt_error": [0.1] * 3, "mz_error": [5] * 3, "gof_stats": [0.1, 0.2, 0.3],
        "scribe_scores": [1, 2, 3], "max_matched_residuals": [0.5] * 3, "manhattan_distances": [5] * 3,
        "frac_lib_int": [1] * 3, "file_name": ["f"] * 3, "time_channel": [0] * 3,
        "silac_channel": [np.nan] * 3, "is_decoy": [False] * 3, "stripped_seq": ["AAAA"] * 3,
        "hyperscore": [10.0, 8.0, 5.0], "__fdc_idx": [0, 1, 2],
    })
    fdc_list_cols = pl.DataFrame({"__fdc_idx": [0, 1, 2], "frag_errors": [[1.0, 2.0]] * 3,
                                  "frag_mz": [[200.0, 300.0]] * 3, "frag_int": [[1.0, 2.0]] * 3})
    # every channel seen in the 4 scans of one window: DIA cycles 0-3
    batch = tmp_path / "decoylibsearch_coeffs_batch0.parquet"
    pl.DataFrame({"seq": [s for s in seqs for _ in range(4)], "z": [2.0] * 12,
                  "coeff": [1.0, 3.0, 2.0, 1.0] * 3, "rt": [10.0] * 12, "Ms1_spec_id": [0] * 12,
                  "spec_id": [1, 2, 3, 4] * 3}).write_parquet(batch)
    dc = MainSearchRows(MainSearchFiles([str(batch)]), ["seq", "z", "coeff", "rt", "Ms1_spec_id", "spec_id"],
                        ["seq", "z"])
    spectra = SimpleNamespace(ms2scans=[SimpleNamespace(scan_num=n, ms1window=[499.0, 501.0]) for n in (1, 2, 3, 4)],
                              ms1scans=[])
    monkeypatch.setattr("src.fdr_analysis.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))
    monkeypatch.setattr("src.fragment_correlation.compute_fragment_correlations",
                        lambda fdc=None, **kwargs: pd.DataFrame(index=range(len(fdc))))
    seen = {}

    def scoring(rows, target_decoy_ratio, results_folder, fdr_threshold, scan_coeffs=None,
                scan_cycles=None, list_cols=None, label_name=None):
        seen["scan_coeffs"] = scan_coeffs
        seen["features"] = fdr_plexset.set_features(rows, scan_coeffs, scan_cycles)
        return pd.Series(0.9, index=rows.index), pd.Series(0.001, index=rows.index)

    monkeypatch.setattr(fdr_plexset, "run_plex_scoring", scoring)
    monkeypatch.setattr("src.fdr_analysis.ms1_quant",
                        lambda *args, **kwargs: args[0].assign(plex_Area=100.0, plex_bg=5.0, plex_snr=20.0,
                                                               plexfitMS1_p=0.9, plexfittrace_spec_all=None,
                                                               plexfittrace_all=None, ms1_apex_scan=0))
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.fdr_analysis.compute_protein_FDR",
                        lambda df, results_folder=None, **kwargs: df.assign(Protein_Qvalue=1.0, protein="P12345"))
    monkeypatch.setattr("src.fdr_analysis.unstring_floats",
                        lambda x: x if isinstance(x, list) else [1.0, 2.0])

    process_data([str(dummy_file)], spectra, None, ms1_tol=20e-6, rt_tol=1.0, im_tol=0.01,
                 target_decoy_ratio=1.0, mass_tag=mass_tag)

    # every scan of every scored precursor, the decoy channel's too
    assert isinstance(seen["scan_coeffs"], pl.DataFrame)
    assert seen["scan_coeffs"].height == 12
    assert seen["features"]["elution_cycles"].to_list() == [4]
    filtered = pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet")
    assert filtered["channel"].tolist() == [0, 4]
    # the plex set's PredVal and Qvalue, in every channel; nothing else at the set level
    assert filtered["PredVal"].tolist() == [0.9, 0.9] and filtered["Qvalue"].tolist() == [0.001, 0.001]
    assert not {"PlexSetScore", "PlexSet_Qvalue", "untag_prec_Qvalue"} & set(filtered.columns)


def test_ms1_quant_leaves_the_decoy_channel_out_of_the_fit(monkeypatch):
    """The decoy channel is a null draw, not a sample: neither its rows nor its
    channel go into the MS1 plex fit."""
    from src import fdr_analysis
    from src.mass_tags import available_tags
    mass_tag = available_tags["PSMtag_5plex"].select_channels(["0", "4"]).with_decoy_channel()
    dat = pd.DataFrame({"seq": [f"(PSMtag_5plex-{c})AAAA" for c in (0, 4, 8)], "z": 2.0,
                        "channel": [0, 4, 8], "is_decoy": False, "is_decoy_channel": [False, False, True],
                        "Qvalue": 0.001})
    seen = {}

    def fake_fit(spectra, fdc, dc, **kwargs):
        seen["channels"], seen["tag"] = fdc["channel"].tolist(), kwargs["tag"]
        return pd.DataFrame(index=fdc.index)

    monkeypatch.setattr(fdr_analysis.ms1_mod, "ms1_cor_channels", fake_fit)
    monkeypatch.setattr(fdr_analysis, "process_ms1_quant", lambda dat, *args, **kwargs: dat)
    fdr_analysis.ms1_quant(dat, None, None, mass_tag, None, None, 10e-6, 1.0, 0.01)
    assert seen["channels"] == [0, 4]
    assert seen["tag"].channel_names == ["0", "4"]

