import os
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest

from src.mass_tags import available_tags
from src.models.spec_lib.library_store import SpectrumLibraryStore
from src.utils.errors import JModError
from src.multi_run import (_PRECURSOR_LEVEL, _PROTEIN_LEVEL, _Units, _id_panels, collect_results, combine_runs,
                           first_pass_decoy_ids, mbr_decoys, mbr_library_rts, mbr_targets,
                           plot_intensity_per_run, plot_lost_to_global_q,
                           plot_run_correlation, precursors_per_protein, precursors_per_run, proteins_per_run)
from tests.models.spec_lib.test_spec_lib import _entry


def _write_run(tmp_path, run_name, rows, proteins=None, channels=None, decoy_channels=None, extra=None):
    """A run's results folder, with an outputs/all_IDs_filtered.parquet of *rows*.

    Each row is (sequence, is_decoy, PredVal, Qvalue); every
    precursor is charge 2, of protein P1 unless *proteins* names one per row,
    and label-free (channel 0) unless *channels* names one per row.
    *decoy_channels* says per row whether it is in the tag's empty channel; the
    column is left out entirely when it is None, as results written before
    decoy channels existed have no such column.  *extra* adds columns.
    """
    folder = tmp_path / run_name
    (folder / "outputs").mkdir(parents=True)
    seqs = [seq for seq, *_ in rows]
    n = len(rows)
    pl.DataFrame({
        "stripped_seq": seqs, "z": [2.0] * n, "untag_prec": [s + "_2" for s in seqs],
        "file_name": [run_name] * n, "channel": channels or [0] * n,
        "is_decoy": [decoy for _, decoy, _, _ in rows],
        "Qvalue": [q for *_, q in rows], "Protein_Qvalue": [0.001] * n,
        "PredVal": [score for _, _, score, _ in rows], "protein": proteins or ["P1"] * n,
        "plex_Area": [1.0] * n,
        "seq": seqs, "silac_channel": [float("nan")] * n, "untag_seq": seqs,
        "rt": [1.0] * n, "mz": [500.0] * n, "prec_im": [float("nan")] * n, "coeff": [1.0] * n,
        **({"is_decoy_channel": decoy_channels} if decoy_channels is not None else {}),
        **(extra or {}),
    }).write_parquet(folder / "outputs" / "all_IDs_filtered.parquet")
    return str(folder)


def _global_q(precursor_table):
    return dict(precursor_table.select("untag_prec", "Global_Qvalue").iter_rows())


class TestGlobalQvalue:
    def test_matches_the_per_run_formula(self, tmp_path):
        # (1 + decoys) / targets * ratio down the score order, then monotonized
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("BBB", False, 0.8, 0.001),
                                         ("CCC", True, 0.7, 0.5), ("EEE", False, 0.6, 0.001)])
        _, precursors, _ = collect_results({1: run}, target_decoy_ratio=0.5, fdr_threshold=0.01)
        assert _global_q(precursors) == pytest.approx(
            {"AAA_2": 0.25, "BBB_2": 0.25, "CCC_2": 1 / 3, "EEE_2": 1 / 3})

    def test_best_score_across_runs_is_used(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.1, 0.001)]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])}
        _, precursors, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert precursors.select("MaxScore", "BestRun").row(0) == (pytest.approx(0.9), 2)

    @pytest.mark.parametrize("rows", [
        [("AAA", False, 0.9, 0.001), ("DDD", True, 0.9, 0.5)],
        [("DDD", True, 0.9, 0.5), ("AAA", False, 0.9, 0.001)],
    ], ids=["target_first", "decoy_first"])
    def test_tied_scores_count_together_whatever_the_row_order(self, tmp_path, rows):
        # One target and one decoy at the same score are one step: both
        # (1 + 1) / 1, whichever row comes first
        _, precursors, _ = collect_results({1: _write_run(tmp_path, "a", rows)},
                                        target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert _global_q(precursors) == {"AAA_2": 2.0, "DDD_2": 2.0}


class TestGlobalProteinQvalue:
    def test_a_protein_is_ranked_by_its_best_precursor_in_any_run(self, tmp_path):
        # P2's best precursor (0.8, run 2) outranks P2's decoy (0.5); its other
        # precursor (0.3) would not.  The decoy shares P2's name and counts apart
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("BBB", False, 0.3, 0.001),
                                              ("DDD", True, 0.5, 0.5)], proteins=["P1", "P2", "P2"]),
                2: _write_run(tmp_path, "b", [("CCC", False, 0.8, 0.001)], proteins=["P2"])}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        # P1 (1 target), P2 (2 targets), decoy (2 targets, 1 decoy), monotonized
        assert dict(ids.select("protein", "Protein_Global_Qvalue").unique().iter_rows()) == \
            pytest.approx({"P1": 0.5, "P2": 0.5})


class TestPrecursorsPerRun:
    def test_missing_area_is_left_out_of_the_log(self):
        df = pl.DataFrame({"run_idx": [1, 1, 2], "channel": [0, 0, 0], "untag_prec": ["AAA_2", "BBB_2", "AAA_2"],
                           "plex_Area": [8.0, float("nan"), 4.0], "Qvalue": [0.001] * 3,
                           "Global_Qvalue": [0.001, 0.5, 0.001]})
        rows = precursors_per_run(df, _Units(df, [1, 2]), fdr_threshold=0.01).sort("run_idx", "untag_prec")
        assert rows.select("run_idx", "untag_prec", "log2_area", "retained").rows() == [
            (1, "AAA_2", 3.0, True), (1, "BBB_2", None, False), (2, "AAA_2", 2.0, True)]

    def test_each_channel_of_a_run_is_its_own_unit(self):
        # AAA in two channels of run 1: two rows, areas not summed, and only
        # channel 4 passing its channel FDR (channel 0 through its plex set)
        df = pl.DataFrame({"run_idx": [1, 1, 2], "channel": [0, 4, 4], "untag_prec": ["AAA_2"] * 3,
                           "plex_Area": [8.0, 4.0, 2.0], "Qvalue": [0.001] * 3,
                           "Channel_Qvalue": [0.5, 0.001, 0.001], "Global_Qvalue": [0.001] * 3})
        units = _Units(df, [1, 2])
        assert units.labels == ["1·0", "1·4", "2·0", "2·4"]
        rows = precursors_per_run(df, units, fdr_threshold=0.01).sort("unit")
        assert rows.select("unit", "log2_area", "qvalue_pass").rows() == [
            (0, 3.0, False), (1, 2.0, True), (3, 1.0, True)]
        assert [lvl.label for lvl in units.id_levels(_PRECURSOR_LEVEL)] == [
            "Channel_Qvalue", "Global_Qvalue", "Qvalue"]
        assert [lvl.label for lvl in units.id_levels(_PROTEIN_LEVEL)] == [
            "Protein_Channel_Qvalue", "Protein_Global_Qvalue", "Protein_Qvalue"]

    def test_without_a_channel_fdr_there_is_no_channel_level(self):
        df = pl.DataFrame({"run_idx": [1, 1], "channel": [0, 4], "untag_prec": ["AAA_2"] * 2,
                           "plex_Area": [8.0, 4.0], "Qvalue": [0.001] * 2, "Global_Qvalue": [0.001] * 2})
        units = _Units(df, [1])
        assert [lvl.label for lvl in units.id_levels(_PRECURSOR_LEVEL)] == ["Global_Qvalue", "Qvalue"]
        assert precursors_per_run(df, units, fdr_threshold=0.01)["qvalue_pass"].all()

    def test_label_free_is_qvalue_and_global_qvalue(self):
        df = pl.DataFrame({"run_idx": [1, 2], "channel": [0, 0], "untag_prec": ["AAA_2"] * 2,
                           "plex_Area": [8.0, 4.0], "Qvalue": [0.001] * 2, "Global_Qvalue": [0.001] * 2})
        assert [lvl.label for lvl in _Units(df, [1, 2]).id_levels(_PRECURSOR_LEVEL)] == [
            "Global_Qvalue", "Qvalue"]


class TestProteinsLostToGlobalQ:
    def test_columns_are_stacked_by_precursor_count(self):
        # P1: 1 precursor, in both runs.  P2: 5 precursors, in run 1.  Both fail
        # the global protein q-value; P3 passes it and is not counted
        rows = ([(1, "P1", "A_2"), (2, "P1", "A_2")] + [(1, "P2", f"B{i}_2") for i in range(5)]
                + [(1, "P3", "C_2")])
        run_idx, protein, untag_prec = zip(*rows)
        df = pl.DataFrame({"run_idx": run_idx, "channel": [0] * len(rows), "protein_group": protein,
                           "untag_prec": untag_prec, "Qvalue": [0.001] * len(rows),
                           "Protein_Qvalue": [0.001] * len(rows),
                           "Protein_Global_Qvalue": [0.5 if p != "P3" else 0.001 for p in protein]})
        units = _Units(df, [1, 2])
        with patch("src.multi_run._save") as save:
            plot_lost_to_global_q(proteins_per_run(df, units, 0.01), _PROTEIN_LEVEL, units, 0.01, "out",
                                  precursors_per_protein(df, 0.01))
        ax = save.call_args.args[0].axes[0]
        # One stack per precursor count, each over the columns for 1 and 2 runs
        assert [[bar.get_height() for bar in stack] for stack in ax.containers] == [
            [0, 1], [0, 0], [0, 0], [1, 0]]
        assert "2 of 3" in ax.get_title()
        assert "Protein_Global_Qvalue < 0.01" in ax.get_title()
        assert "Protein_Qvalue < 0.01" in ax.get_xlabel()

    def test_units_are_counted_at_the_plex_set_level_not_the_channel_fdr(self):
        # AAA is a run-level ID in both channels of run 1, but fails the channel FDR in one:
        # it counts in both, as the run-level ID it is
        df = pl.DataFrame({"run_idx": [1, 1], "channel": [0, 4], "untag_prec": ["AAA_2"] * 2,
                           "plex_Area": [8.0, 4.0], "Qvalue": [0.001] * 2,
                           "Channel_Qvalue": [0.001, 0.5], "Global_Qvalue": [0.5] * 2})
        units = _Units(df, [1])
        with patch("src.multi_run._save") as save:
            plot_lost_to_global_q(precursors_per_run(df, units, 0.01), _PRECURSOR_LEVEL, units, 0.01, "out")
        ax = save.call_args.args[0].axes[0]
        assert [bar.get_height() for bar in ax.containers[0]] == [0, 1]
        assert "Qvalue < 0.01" in ax.get_xlabel()


def _two_run_ids(**columns):
    """Two runs of channels 0 and 4, each with 12 run-level precursor IDs, plus *columns*."""
    rows = [(run, ch, f"P{p}_2") for run in (1, 2) for ch in (0, 4) for p in range(12)]
    run_idx, channel, untag_prec = zip(*rows)
    return pl.DataFrame({"run_idx": run_idx, "channel": channel, "untag_prec": untag_prec,
                         "plex_Area": np.linspace(1e5, 1e6, len(rows)), "Qvalue": [0.001] * len(rows),
                         "Global_Qvalue": [0.001] * len(rows),
                         **{name: values(rows) for name, values in columns.items()}})


def _panel_titles_of(plot, df):
    units = _Units(df, [1, 2])
    with patch("src.multi_run._save") as save:
        plot(precursors_per_run(df, units, 0.01), units, 0.01, "out")
    return [ax.get_title() for ax in save.call_args.args[0].axes if ax.get_title()]


class TestIntensityPlotsSayWhichIds:
    @pytest.mark.parametrize("plot", [plot_intensity_per_run, plot_run_correlation])
    def test_without_a_channel_fdr_one_panel_of_the_run_level_ids(self, plot):
        assert _panel_titles_of(plot, _two_run_ids()) == ["precursors at Qvalue < 0.01"]

    @pytest.mark.parametrize("plot", [plot_intensity_per_run, plot_run_correlation])
    def test_with_a_channel_fdr_a_second_panel_of_those_passing_it(self, plot):
        df = _two_run_ids(Channel_Qvalue=lambda rows: [0.001] * len(rows))
        assert _panel_titles_of(plot, df) == ["precursors at Qvalue < 0.01",
                                              "precursors at Channel_Qvalue < 0.01"]

    def test_the_channel_panel_keeps_only_the_precursors_passing_their_channel_fdr(self):
        # run 1's channel 0 fails its channel FDR throughout
        df = _two_run_ids(Channel_Qvalue=lambda rows: [0.5 if (run, ch) == (1, 0) else 0.001
                                                       for run, ch, _ in rows])
        units = _Units(df, [1, 2])
        (_, run_level), (_, channel_level) = _id_panels(precursors_per_run(df, units, 0.01), units, 0.01)
        assert sorted(run_level["unit"].unique().to_list()) == [0, 1, 2, 3]
        assert sorted(channel_level["unit"].unique().to_list()) == [1, 2, 3]

    def test_a_channel_fdr_nothing_passes_leaves_its_correlation_panel_blank(self):
        df = _two_run_ids(Channel_Qvalue=lambda rows: [0.5] * len(rows))
        assert len(_panel_titles_of(plot_run_correlation, df)) == 2


def _first_pass_ids(rows, is_decoy=False, qvalue=0.001):
    """A combined first-pass table of (run_idx, untag_prec, rt, PredVal) rows, all
    target IDs passing the run-level FDR (or decoys, with *is_decoy*)."""
    run_idx, untag_prec, rt, pred_val = zip(*rows)
    n = len(rows)
    return pl.DataFrame({"run_idx": run_idx, "untag_prec": untag_prec, "rt": rt, "PredVal": pred_val,
                         "Qvalue": [qvalue] * n, "Global_Qvalue": [qvalue] * n,
                         "is_decoy": [is_decoy] * n})


class TestMbrLibraryRts:
    def test_runs_are_aligned_to_the_run_with_most_ids(self, tmp_path):
        # Run 2 has the most IDs; run 1 elutes everything 2 minutes later, and
        # also has one precursor run 2 lacks
        shared = [(f"P{i}_2", 10.0 + i) for i in range(40)]
        rows = ([(2, prec, rt, 0.9) for prec, rt in shared + [("REF_2", 60.0), ("REF2_2", 61.0)]]
                + [(1, prec, rt + 2.0, 0.9) for prec, rt in shared] + [(1, "ONLY_2", 72.0, 0.9)])
        rts = dict(mbr_library_rts(_first_pass_ids(rows), 0.01, str(tmp_path)).select("untag_prec", "rt").iter_rows())
        assert rts["P5_2"] == pytest.approx(15.0)      # the reference run's own RT
        assert rts["ONLY_2"] == pytest.approx(70.0)    # aligned onto the reference's time scale
        assert (tmp_path / "library_size_by_run.png").is_file()
        assert (tmp_path / "lowess" / "run_1.png").is_file()

    def test_best_scoring_channel_gives_the_rt(self, tmp_path):
        rows = [(1, "AAA_2", 10.0, 0.9), (1, "AAA_2", 12.0, 0.5)]  # e.g. two channels of one run
        assert mbr_library_rts(_first_pass_ids(rows), 0.01, str(tmp_path)).rows() == [("AAA_2", False, 10.0)]

    def test_decoys_go_through_the_targets_selection_and_alignment(self, tmp_path):
        # Run 1 elutes 2 minutes later than run 2, the reference; the alignment
        # is the targets' and moves the decoys with them
        shared = [(f"P{i}_2", 10.0 + i) for i in range(40)]
        targets = _first_pass_ids([(2, prec, rt, 0.9) for prec, rt in shared + [("REF_2", 60.0)]]
                                  + [(1, prec, rt + 2.0, 0.9) for prec, rt in shared])
        decoys = pl.concat([_first_pass_ids([(1, "DECOY_2", 32.0, 0.5), (2, "REFDECOY_2", 40.0, 0.5)],
                                            is_decoy=True),
                            _first_pass_ids([(1, "FAILS_2", 30.0, 0.1)], is_decoy=True, qvalue=0.5)])
        rts = mbr_library_rts(targets, 0.01, str(tmp_path), decoy_ids=decoys)
        decoy_rts = dict(rts.filter(pl.col("is_decoy")).select("untag_prec", "rt").iter_rows())
        assert decoy_rts == pytest.approx({"DECOY_2": 30.0, "REFDECOY_2": 40.0})
        assert rts.filter(~pl.col("is_decoy")).height == 41

    def test_the_reference_is_the_run_with_most_target_ids(self, tmp_path):
        shared = [(f"P{i}_2", 10.0 + i) for i in range(40)]
        targets = _first_pass_ids([(1, prec, rt, 0.9) for prec, rt in shared + [("ONE_2", 70.0)]]
                                  + [(2, prec, rt + 2.0, 0.9) for prec, rt in shared])
        decoys = _first_pass_ids([(2, f"D{i}_2", 20.0, 0.5) for i in range(10)], is_decoy=True)
        rts = mbr_library_rts(targets, 0.01, str(tmp_path), decoy_ids=decoys)
        assert dict(rts.select("untag_prec", "rt").iter_rows())["P5_2"] == pytest.approx(15.0)  # run 1's


class TestFirstPassDecoyIds:
    def test_the_decoys_passing_the_run_level_fdr_outside_the_decoy_channel(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("DDD", True, 0.8, 0.001), ("EEE", True, 0.7, 0.5),
                ("FFF", True, 0.6, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, decoy_channels=[False, False, False, True]),
                2: _write_run(tmp_path, "b", [("GGG", True, 0.9, 0.001)])}
        ids = first_pass_decoy_ids(runs, 0.01)
        assert ids.select("run_idx", "untag_prec").rows() == [(1, "DDD_2"), (2, "GGG_2")]
        assert ids["is_decoy"].all()


def _edgecase_targets():
    from tests.models.spec_lib.test_library_store import _edgecases_store
    return _edgecases_store()


class TestMbrDecoys:
    """The first pass's decoys made again from the input library."""

    def test_each_decoy_is_its_first_pass_decoy_with_its_own_rt(self):
        from src.models.spec_lib import spec_lib
        from tests.models.spec_lib.test_library_store import _entry_data
        first_pass = spec_lib.create_decoy_lib(_edgecase_targets(), rules="rev")
        nt = first_pass.n_targets
        picked = [nt + 1, nt]
        decoy_rts = pl.DataFrame({"untag_prec": [f"{first_pass.mod_seq[i]}_{int(first_pass.prec_z[i])}"
                                                 for i in picked],
                                  "rt": [55.0, 44.0]})
        decoys = mbr_decoys(_edgecase_targets(), decoy_rts, None, None, "rev")
        assert [_entry_data(decoys, k) for k in range(2)] == [_entry_data(first_pass, i) for i in picked]
        assert list(decoys.iRT) == [55.0, 44.0]

    def test_a_decoy_no_target_makes_is_left_out(self, app_log):
        decoy_rts = pl.DataFrame({"untag_prec": ["KEDITPEP_2"], "rt": [10.0]})
        assert mbr_decoys(_edgecase_targets(), decoy_rts, None, None, "rev") is None
        assert any("could not be made again" in r.getMessage() for r in app_log)

    def test_none_when_the_first_pass_has_no_decoys(self):
        assert mbr_decoys(_edgecase_targets(), None, None, None, "rev") is None


class TestMbrTargets:
    def test_tagged_and_detagged_entries_match_on_untag_prec(self):
        frags = {'b2_1': [200.0, 1.0], 'y2_1': [300.0, 0.5]}
        targets = SpectrumLibraryStore.from_dict({
            ("PEPTIDEK", 2.0): _entry("PEPTIDEK", "PEPTIDEK", 464.7, 2.0, frags),
            ("(mTRAQ-0)ELVISK", 2.0): _entry("(mTRAQ-0)ELVISK", "ELVISK", 400.2, 2.0, frags),
            ("NOTFOUNDK", 2.0): _entry("NOTFOUNDK", "NOTFOUNDK", 500.3, 2.0, frags),
        })
        library_rts = pl.DataFrame({"untag_prec": ["ELVISK_2", "PEPTIDEK_2"], "rt": [40.0, 30.0]})
        mbr = mbr_targets(targets, library_rts, available_tags["mTRAQ"], None)
        assert list(zip(mbr.mod_seq, mbr.iRT)) == [("PEPTIDEK", 30.0), ("(mTRAQ-0)ELVISK", 40.0)]


class TestGroupedResults:
    def test_run_level_targets_are_kept_sorted_by_precursor(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("BBB", False, 0.9, 0.001), ("AAA", False, 0.8, 0.001),
                                              ("DDD", True, 0.7, 0.001), ("CCC", False, 0.1, 0.2)]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])}
        grouped, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        # No decoy, nothing failing the run-level FDR, and no filter on the global q-value
        assert grouped.select("untag_prec", "run_idx").rows() == [("AAA_2", 1), ("AAA_2", 2), ("BBB_2", 1)]
        assert "Global_Qvalue" in grouped.columns

    def test_multiplexed_runs_have_the_same_qvalue_names(self, tmp_path):
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001),
                                         ("BBB", True, 0.1, 0.5)], channels=[0, 4, 0])
        grouped, precursors, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert {"Qvalue", "Global_Qvalue", "Protein_Global_Qvalue"} <= set(grouped.columns)
        assert not [c for c in grouped.columns if c.startswith("PlexSet")]
        assert "Global_Qvalue" in precursors.columns

    def test_coeff_and_prec_im_are_kept_only_when_the_runs_have_them(self, tmp_path):
        with_them = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])
        grouped, _, _ = collect_results({1: with_them}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert {"coeff", "prec_im"} <= set(grouped.columns)

        without = _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])
        parquet = os.path.join(without, "outputs", "all_IDs_filtered.parquet")
        pl.read_parquet(parquet).drop("coeff", "prec_im").write_parquet(parquet)
        grouped, _, _ = collect_results({1: without}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert not {"coeff", "prec_im"} & set(grouped.columns)

    def test_channel_qvalue_is_carried_when_the_runs_have_it(self, tmp_path):
        """It is written only once the channel-level FDR has run, so the combined
        results take it when it is there and do without it when it is not."""
        without = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])
        grouped, _, _ = collect_results({1: without}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert "Channel_Qvalue" not in grouped.columns

        with_it = _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)])
        parquet = os.path.join(with_it, "outputs", "all_IDs_filtered.parquet")
        pl.read_parquet(parquet).with_columns(Channel_Qvalue=pl.lit(0.004)).write_parquet(parquet)
        grouped, _, _ = collect_results({1: with_it}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert grouped["Channel_Qvalue"].to_list() == [pytest.approx(0.004)]

    def test_table_beside_every_plot_in_its_folder(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("DDD", True, 0.1, 0.9)]
        runs = {i: _write_run(tmp_path, name, rows) for i, name in enumerate("abc", start=1)}
        experiment_dir = tmp_path / "experiment"
        experiment_dir.mkdir()
        combine_runs(runs, str(experiment_dir), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert sorted(p.name for p in (experiment_dir / "experiment_results").iterdir()) == [
            "01_precursors_per_run.png", "02_proteins_per_run.png", "03_precursor_data_completeness.png",
            "04_protein_data_completeness.png", "05_intensity_per_run.png", "06_run_correlation.png",
            "07_precursors_lost_to_global_q.png", "08_proteins_lost_to_global_q.png",
            "run_index.txt"]
        assert (experiment_dir / "combined_filtered_IDs.parquet").is_file()

    def test_channels_make_one_run_comparable(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("AAA", False, 0.8, 0.001), ("DDD", True, 0.1, 0.9)]
        runs = {1: _write_run(tmp_path, "a", rows, channels=[0, 4, 0])}
        experiment_dir = tmp_path / "experiment"
        experiment_dir.mkdir()
        combine_runs(runs, str(experiment_dir), target_decoy_ratio=1.0, fdr_threshold=0.01)
        # One run of two channels is two (run, channel) units, enough to compare
        names = {p.name for p in (experiment_dir / "experiment_results").iterdir()}
        assert {"00_channel_colors.png", "03_precursor_data_completeness.png"} <= names

    def test_single_run_gets_only_the_per_run_plots(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("DDD", True, 0.1, 0.9)])}
        experiment_dir = tmp_path / "experiment"
        experiment_dir.mkdir()
        combine_runs(runs, str(experiment_dir), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert sorted(p.name for p in (experiment_dir / "experiment_results").iterdir()) == [
            "01_precursors_per_run.png", "02_proteins_per_run.png", "05_intensity_per_run.png",
            "run_index.txt"]

    def test_earlier_results_are_kept(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        experiment_dir = tmp_path / "experiment"
        (experiment_dir / "experiment_results").mkdir(parents=True)
        (experiment_dir / "combined_filtered_IDs.parquet").write_text("earlier experiment")
        combine_runs(runs, str(experiment_dir), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert (experiment_dir / "combined_filtered_IDs.parquet").read_text() == "earlier experiment"
        # Both datestamped
        assert len(list(experiment_dir.glob("combined_filtered_IDs_*.parquet"))) == 1
        assert len(list(experiment_dir.glob("experiment_results_*"))) == 1


class TestDecoyChannel:
    """The tag's empty channel is searched like any other, but it is a null draw,
    so nothing of it reaches the combined IDs -- and so nothing of it reaches the
    per-run counts and plots or the MBR library, which read them."""

    def test_decoy_channel_rows_are_left_out(self, tmp_path):
        run = _write_run(tmp_path, "a",
                         [("AAA", False, 0.9, 0.001), ("AAA", False, 0.8, 0.001),
                          ("BBB", False, 0.7, 0.001)],
                         channels=[0, 16, 16], decoy_channels=[False, True, True])
        ids, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids.select("untag_prec", "channel").rows() == [("AAA_2", 0)]

    def test_the_decoy_channel_does_not_count_towards_the_global_q_value(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("CCC", True, 0.7, 0.5)]
        without = _write_run(tmp_path, "a", rows, channels=[0, 0],
                             decoy_channels=[False, False])
        with_decoys = _write_run(tmp_path, "b", rows + [("BBB", False, 0.8, 0.001)],
                                 channels=[0, 0, 16], decoy_channels=[False, False, True])
        _, plain, _ = collect_results({1: without}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        _, with_decoy_channel, _ = collect_results({1: with_decoys}, target_decoy_ratio=1.0,
                                                   fdr_threshold=0.01)
        assert _global_q(with_decoy_channel) == pytest.approx(_global_q(plain))

    def test_results_written_without_the_column_are_unaffected(self, tmp_path):
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])
        ids, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids.select("untag_prec").rows() == [("AAA_2",)]

    def test_the_mbr_library_leaves_the_decoy_channel_out(self, tmp_path):
        run = _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("BBB", False, 0.8, 0.001)],
                         channels=[0, 16], decoy_channels=[False, True])
        ids, _, _ = collect_results({1: run}, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert sorted(ids["untag_prec"].unique()) == ["AAA_2"]


class TestExperimentProteinGroups:
    """The experiment's protein groups (fdr_protein.experiment_protein_fdr):
    one set for every run, and every protein q-value on it."""

    def test_every_run_gets_the_same_groups(self, tmp_path):
        # Each run alone gives the shared precursor S to its own protein; over
        # both, P1 and P2 explain two each, and P1's best precursor is better
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("SSS", False, 0.8, 0.002)],
                              proteins=["P1", "P1;P2"]),
                2: _write_run(tmp_path, "b", [("BBB", False, 0.9, 0.005), ("SSS", False, 0.8, 0.002)],
                              proteins=["P2", "P1;P2"])}
        ids, _, maps = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01, protein_mode="parsimony")
        shared = ids.filter(pl.col("untag_prec") == "SSS_2")
        assert shared["protein_group"].to_list() == ["P1", "P1"]
        assert maps[False]["P1;P2"] == "P1"

    def test_the_runs_protein_qvalues_are_replaced(self, tmp_path):
        # The run wrote Protein_Qvalue 0.001 (_write_run); a lone target group is 1 / 1
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids["Protein_Qvalue"].to_list() == pytest.approx([1.0])
        assert ids["Protein_Global_Qvalue"].to_list() == pytest.approx([1.0])

    def test_the_channel_qvalues_count_the_decoy_channel_then_drop_it(self, tmp_path):
        # Channel 0: P1 at 0.9, P2 at 0.3; the decoy channel's P1 at 0.5 sits
        # between them, so both are (1 + 1) / 2.  Without it they would be 0.5
        rows = [("AAA", False, 0.9, 0.001), ("BBB", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["P1", "P2", "P1"], channels=[0, 0, 8],
                              decoy_channels=[False, False, True],
                              extra={"ChannelScore": [0.9, 0.3, 0.5], "Channel_Qvalue": [0.001, 0.001, None]})}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert ids["channel"].to_list() == [0, 0]
        assert ids["Protein_Channel_Qvalue"].to_list() == pytest.approx([1.0, 1.0])

    def test_an_earlier_pass_groups_are_used(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("SSS", False, 0.8, 0.001)],
                              proteins=["P1", "P1;P2"])}
        ids, _, maps = collect_results(runs, 1.0, 0.01, protein_maps={False: {"P1": "P1", "P1;P2": "P2"},
                                                                       True: {}})
        assert dict(ids.select("untag_prec", "protein_group").iter_rows()) == {"AAA_2": "P1", "SSS_2": "P2"}

    def test_the_groups_are_written_and_read_back(self, tmp_path):
        from src.multi_run import read_protein_groups, write_protein_groups
        maps = {False: {"P1": "P1", "P1;P2": "P1"}, True: {"P9": "P9"}}
        write_protein_groups(maps, str(tmp_path / "protein_groups.parquet"))
        assert read_protein_groups(str(tmp_path / "protein_groups.parquet")) == maps

    def test_combine_runs_writes_the_groups(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        with patch("src.multi_run._save"):
            combine_runs(runs, str(tmp_path), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert (tmp_path / "protein_groups.parquet").exists()


class TestCombinedProteins:
    """combined_proteins.parquet: one row per target group, run and channel."""

    def _proteins(self, runs, fdr_threshold=0.01):
        from src.multi_run import combined_proteins
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        return combined_proteins(ids, fdr_threshold)

    def test_one_row_per_group_run_and_channel(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001),
                                              ("BBB", False, 0.8, 0.001)],
                              proteins=["KRAS", "KRAS", "NRAS"], channels=[0, 4, 0]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)], proteins=["KRAS"])}
        proteins = self._proteins(runs)
        assert proteins.select("protein_group", "run_idx", "channel").rows() == [
            ("KRAS", 1, 0), ("KRAS", 1, 4), ("KRAS", 2, 0), ("NRAS", 1, 0)]
        assert proteins.columns == ["protein_group", "run_idx", "file_name", "channel", "silac_channel",
                                    "Protein_Intensity", "N_Precursors_Global", "Protein_Qvalue",
                                    "Protein_Global_Qvalue"]
        assert proteins["Protein_Intensity"].is_nan().all()

    def test_global_precursors_count_untagged_precursors_at_global_q(self, tmp_path):
        # Global q ((1 + decoys) / targets, monotonized): AAA, BBB and CCC
        # 1/3, the decoy DDD then EEE 1/2.  At 0.4, KRAS counts AAA (two
        # channels, two runs: one precursor) and BBB, not CCC, which fails the
        # run level; NRAS's EEE fails global q, so it counts none
        rows = [("AAA", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001), ("BBB", False, 0.8, 0.001),
                ("CCC", False, 0.7, 0.5), ("DDD", True, 0.6, 0.001), ("EEE", False, 0.5, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["KRAS", "KRAS", "KRAS", "KRAS", "HRAS", "NRAS"],
                              channels=[0, 4, 0, 0, 0, 0]),
                2: _write_run(tmp_path, "b", [("AAA", False, 0.9, 0.001)], proteins=["KRAS"])}
        counts = dict(self._proteins(runs, fdr_threshold=0.4).select("protein_group", "N_Precursors_Global").unique().iter_rows())
        assert counts == {"KRAS": 2, "NRAS": 0}

    def test_qvalues_match_the_combined_ids(self, tmp_path):
        rows = [("AAA", False, 0.9, 0.001), ("BBB", False, 0.9, 0.001), ("AAA", False, 0.9, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["KRAS", "NRAS", "KRAS"], channels=[0, 0, 8],
                              decoy_channels=[False, False, True],
                              extra={"ChannelScore": [0.9, 0.3, 0.5], "Channel_Qvalue": [0.001, 0.001, None]})}
        ids, _, _ = collect_results(runs, target_decoy_ratio=1.0, fdr_threshold=0.01)
        from src.multi_run import combined_proteins
        proteins = combined_proteins(ids, 0.01)
        q = ["Protein_Qvalue", "Protein_Channel_Qvalue", "Protein_Global_Qvalue"]
        expected = ids.select("protein_group", "run_idx", "channel", *q).unique().sort("protein_group")
        assert proteins.select("protein_group", "run_idx", "channel", *q).rows() == expected.rows()

    def test_combine_runs_writes_it(self, tmp_path):
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)])}
        with patch("src.multi_run._save"):
            combine_runs(runs, str(tmp_path), target_decoy_ratio=1.0, fdr_threshold=0.01)
        assert pl.read_parquet(tmp_path / "combined_proteins.parquet")["protein_group"].to_list() == ["P1"]


class TestReusedProteinGroups:
    """combine_runs with an earlier pass's groups (protein_groups_from): its
    target groups, for targets and decoys both."""

    def _first_pass(self, tmp_path, targets):
        from src.multi_run import write_protein_groups
        path = str(tmp_path / "protein_groups.parquet")
        write_protein_groups({False: targets, True: {"KRAS": "KRAS"}}, path)
        return path

    def test_decoys_take_their_targets_groups(self, tmp_path):
        from src.multi_run import read_protein_groups
        groups = self._first_pass(tmp_path, {"KRAS;NRAS": "KRAS", "KRAS": "KRAS"})
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001), ("SSS", True, 0.8, 0.001)],
                              proteins=["KRAS", "KRAS;NRAS"])}
        out_dir = tmp_path / "out"
        out_dir.mkdir()
        with patch("src.multi_run._save"):
            combine_runs(runs, str(out_dir), 1.0, 0.01, protein_groups_from=groups)
        written = read_protein_groups(str(out_dir / "protein_groups.parquet"))
        assert written[True]["KRAS;NRAS"] == "KRAS"   # the decoy, through the targets' groups

    def test_a_string_in_no_group_fails(self, tmp_path):
        groups = self._first_pass(tmp_path, {"KRAS": "KRAS"})
        runs = {1: _write_run(tmp_path, "a", [("AAA", False, 0.9, 0.001)], proteins=["HRAS"])}
        with patch("src.multi_run._save"), pytest.raises(JModError):
            combine_runs(runs, str(tmp_path), 1.0, 0.01, protein_groups_from=groups)

    def test_picked_reaches_the_global_qvalue(self, tmp_path):
        # The KRAS target loses to its decoy: no q-value under picked
        rows = [("AAA", False, 0.4, 0.001), ("BBB", True, 0.5, 0.001), ("CCC", False, 0.9, 0.001)]
        runs = {1: _write_run(tmp_path, "a", rows, proteins=["KRAS", "KRAS", "NRAS"])}
        ids, _, _ = collect_results(runs, 1.0, 0.01, protein_method="picked")
        q = dict(ids.select("protein_group", "Protein_Global_Qvalue").iter_rows())
        assert q["KRAS"] is None or np.isnan(q["KRAS"])
        assert q["NRAS"] == pytest.approx(1.0)
