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

from src.utils.io.read_output import MainSearchFiles, MainSearchRows


def _score_and_report(monkeypatch, search_file, spectra, library, mass_tag=None):
    """run_jmod.score_and_report on *search_file*, as process_run calls it, the
    run's folder two levels up from it, as the main search's batches are in
    <run>/outputs/.  The tests stub get_large_prec; merging the batches back is
    not what they test."""
    from src import run_jmod
    monkeypatch.setattr(run_jmod, "merge_main_search", lambda *args: None)
    run_state = types.SimpleNamespace(results_folder=os.path.dirname(os.path.dirname(str(search_file))),
                                      opt_ms1_tol=20e-6, opt_rt_tol=1.0, opt_im_precision=0.01,
                                      opt_im_accuracy=None, target_decoy_ratio=1.0)
    run_jmod.score_and_report([str(search_file)], spectra, library, mass_tag, None, None, 1.0, run_state)


def test_score_and_report_creates_output_files(tmp_path, monkeypatch):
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
    monkeypatch.setattr("src.run_jmod.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))

    monkeypatch.setattr("src.fdr.score_run.score_precursors",
                        lambda fdc, *args, **kwargs: fdc.assign(
                            PredVal=[0.5, 0.7],
                            Qvalue=[0.01, 0.02],
                        ))

    monkeypatch.setattr("src.ms1_quant.ms1_quant",
                        lambda *args, **kwargs: args[0].assign(plex_Area=[100.0, 0.0], plex_bg=[5.0, 5.0],
                                                               plex_snr=[20.0, 0.0], plexfitMS1_p=[0.9, 0.1],
                                                               # no MS1 fit window
                                                               plexfittrace_spec_all=[None, None],
                                                               plexfittrace_all=[None, None], ms1_apex_scan=[0, 0]))

    monkeypatch.setattr("src.fdr.score_run.compute_protein_FDR",
                        lambda df, results_folder=None, **kwargs: df.assign(
                            Protein_Qvalue=1.0,
                            protein="P12345"
                        ))

    _score_and_report(monkeypatch, dummy_file, spectra, library)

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
    # all_precursors.parquet has every column the filtered tables have: gauss_r2_joint,
    # and MS1_quality (NaN outside the filtered IDs)
    every_row = pd.read_parquet(tmp_path.parent / "outputs/all_precursors.parquet")
    for table in ("filtered_precursors.parquet", "filtered_IDs.parquet"):
        columns = pd.read_parquet(tmp_path.parent / table).columns
        assert "MS1_quality" in columns and set(columns) <= set(every_row.columns)
    assert "gauss_r2_joint" in every_row.columns


def test_score_and_report_flags_and_filters_the_decoy_channel(tmp_path, monkeypatch):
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
    monkeypatch.setattr("src.run_jmod.get_large_prec",
                        lambda *args, **kwargs: (None, fdc, dc, fdc_list_cols))
    # A 2-channel tag: the plex sets are scored, every row (the decoy channel's
    # too) getting its set's PredVal and Qvalue.  The scoring needs spectra; not
    # what this tests
    monkeypatch.setattr("src.fdr.score_run._plex_set_scores",
                        lambda rows, *args, **kwargs: (pd.Series(0.9, index=rows.index),
                                                       pd.Series(0.001, index=rows.index)))
    monkeypatch.setattr("src.ms1_quant.ms1_quant",
                        lambda *args, **kwargs: args[0].assign(plex_Area=100.0, plex_bg=5.0, plex_snr=20.0,
                                                               plexfitMS1_p=0.9, plexfittrace_spec_all=None,
                                                               plexfittrace_all=None, ms1_apex_scan=0))
    # The channel FDR needs spectra; not what this tests
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.fdr.score_run.compute_protein_FDR",
                        lambda df, results_folder=None, **kwargs: df.assign(Protein_Qvalue=1.0,
                                                                            protein="P12345"))

    _score_and_report(monkeypatch, dummy_file, None, None, mass_tag=mass_tag)

    all_ids = pd.read_parquet(tmp_path.parent / "outputs/all_precursors.parquet")
    assert dict(zip(all_ids["channel"], all_ids["is_decoy_channel"])) == {0: False, 8: True}
    filtered = pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet")
    assert filtered["channel"].tolist() == [0, 0]
    assert "is_decoy_channel" in pd.read_parquet(tmp_path.parent / "outputs/all_IDs_filtered.parquet").columns


def test_score_and_report_plexset_scoring_reads_the_main_search_rows(tmp_path, monkeypatch):
    """With 2 or more real channels the plex sets are scored, and the elution
    features read the per-scan coefficients.  get_large_prec hands
    those over as a MainSearchRows reader, not a frame: score_and_report must
    read them for the scored precursors (it once passed the reader on, and every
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
    monkeypatch.setattr("src.run_jmod.get_large_prec",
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
    monkeypatch.setattr("src.ms1_quant.ms1_quant",
                        lambda *args, **kwargs: args[0].assign(plex_Area=100.0, plex_bg=5.0, plex_snr=20.0,
                                                               plexfitMS1_p=0.9, plexfittrace_spec_all=None,
                                                               plexfittrace_all=None, ms1_apex_scan=0))
    monkeypatch.setattr("src.fdr.fdr_channel.run_channel_fdr", lambda *args, **kwargs: None)
    monkeypatch.setattr("src.fdr.score_run.compute_protein_FDR",
                        lambda df, results_folder=None, **kwargs: df.assign(Protein_Qvalue=1.0, protein="P12345"))

    _score_and_report(monkeypatch, dummy_file, spectra, None, mass_tag=mass_tag)

    # every scan of every scored precursor, the decoy channel's too
    assert isinstance(seen["scan_coeffs"], pl.DataFrame)
    assert seen["scan_coeffs"].height == 12
    assert seen["features"]["elution_cycles"].to_list() == [4]
    filtered = pd.read_parquet(tmp_path.parent / "filtered_IDs.parquet")
    assert filtered["channel"].tolist() == [0, 4]
    # the plex set's PredVal and Qvalue, in every channel; nothing else at the set level
    assert filtered["PredVal"].tolist() == [0.9, 0.9] and filtered["Qvalue"].tolist() == [0.001, 0.001]
    assert not {"PlexSetScore", "PlexSet_Qvalue", "untag_prec_Qvalue"} & set(filtered.columns)


def test_apex_prior_scales_from_the_fitted_tolerances():
    """RT tolerance = 4 sigma + 8 elution sd; IM accuracy tolerance = b ln(100)."""
    from src.utils.io.read_output import apex_prior_scales
    rt_sigma, im_scale = apex_prior_scales(1.0, 0.1, 0.02)
    assert rt_sigma == pytest.approx((1.0 - 8 * 0.1 / 2.3548200450309493) / 4)
    assert im_scale == pytest.approx(0.02 / np.log(100))
    assert apex_prior_scales(0.1, 1.0, None) == (1e-6, None)                 # never below 1e-6
    assert apex_prior_scales(1.0, None, None) == (None, None)                # nothing fitted
